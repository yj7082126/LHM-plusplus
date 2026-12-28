"""Keep one LHM++ avatar on the receiver GPU and animate incoming LAN motion."""

import argparse
import hashlib
import json
import os
import select
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from accelerate import PartialState
from PIL import Image

from core.models import ModelHumanA4OLRM
from core.runners.infer.utils import prepare_motion_seqs
from core.structures.bbox import Bbox
from core.utils.hf_hub import wrap_model_hub
from engine.pose_estimation.pose_estimator import PoseEstimator
from engine.telepresence import (
    ASSET_FILES,
    PACKET_SIZE,
    PROFILE,
    VERSION,
    ControlChannel,
    LatestValue,
    decode_motion,
)
from engine.telepresence_viewer import TelepresenceViewer

DEFAULT_MODEL = (
    "pretrained_models/huggingface/models--3DAIGC--LHMPP-700M/"
    "snapshots/3a99c3e27e3ee035506dce81686e6943e9fe62a8"
)


def receive_updates(control, udp, session, latest, stop, stats):
    """Drain incoming updates independently of rendering and answer control heartbeats."""
    last_sequence = -1
    end_at = None
    last_ping = time.monotonic()
    sockets = [control.socket] if udp is None else [udp, control.socket]
    try:
        while not stop.is_set() and (end_at is None or time.monotonic() < end_at):
            readable, _, _ = select.select(sockets, [], [], 0.1)
            data = None
            if udp is not None and udp in readable:
                data, peer = udp.recvfrom(PACKET_SIZE + 1)
                if peer[0] != control.socket.getpeername()[0]:
                    continue
            if control.socket in readable:
                t1 = time.monotonic_ns() // 1000
                message = control.receive()
                if isinstance(message, bytes):
                    if udp is not None:
                        raise ValueError("TCP motion received in a UDP session")
                    data = message
                elif message["type"] == "END":
                    stats["sent_packets"] = message["sent_packets"]
                    end_at = time.monotonic() + 0.25
                elif message["type"] == "PING":
                    last_ping = time.monotonic()
                    stats["rtt_ms"] = message.get("rtt_ms")
                    stats["clock_offset_us"] = message.get("clock_offset_us")
                    stats["sender"] = message.get("sender", {})
                    control.send({
                        "type": "PONG", "t0": message["t0"], "t1": t1,
                        "t2": time.monotonic_ns() // 1000, "stats": dict(stats),
                    })
                else:
                    raise ValueError(f"Unexpected control message: {message['type']}")
            if data is not None:
                try:
                    packet = decode_motion(data, session)
                except ValueError as error:
                    stats["invalid_packets"] += 1
                    print(f"Rejected motion packet: {error}", flush=True)
                    continue
                sequence = packet["sequence"]
                if sequence <= last_sequence:
                    stats["obsolete_packets"] += 1
                    continue
                stats["sequence_gaps"] += sequence - last_sequence - 1
                last_sequence = sequence
                stats["received_packets"] += 1
                stats["received_bytes"] += len(data) + (4 if udp is None else 0)
                packet["received_us"] = time.monotonic_ns() // 1000
                stats["last_received_us"] = packet["received_us"]
                latest.put(packet)
            if end_at is None and time.monotonic() - last_ping > 10:
                raise TimeoutError("Sender heartbeat timed out")
        stats["missing_packets_estimate"] = (
            stats.get("sent_packets", last_sequence + 1) - stats["received_packets"]
        )
        latest.close()
    except Exception as error:
        if not stop.is_set():
            latest.close(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0", help="LAN interface to listen on")
    parser.add_argument("--port", type=int, default=5555, help="TCP control port; UDP uses port + 1")
    parser.add_argument("--transport", choices=["udp", "tcp"], default="udp", help="Motion transport")
    parser.add_argument("--device", default="cuda:0", help="LHM++ device")
    parser.add_argument("--identity", default="00000_yuliang", help="Reference-image identity prefix")
    parser.add_argument("--identity_dir", default="assets/example_multi_images", type=Path,
                        help="Identity image directory")
    parser.add_argument("--assets_dir", default="pretrained_models/human_model_files", type=Path,
                        help="Human-model asset directory")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local LHM++ checkpoint")
    parser.add_argument("--headless", action="store_true", help="Disable local desktop preview")
    parser.add_argument("--web-port", type=int, default=8080, help="Browser viewer port; 0 disables it")
    parser.add_argument("--record-dir", type=Path, help="Record rendered PNGs and timing metadata")
    args = parser.parse_args()
    args.headless = args.headless or (os.name != "nt" and not os.environ.get("DISPLAY"))

    # 1. Accept one sender and verify the model conventions before initializing the avatar.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.host, args.port))
    listener.listen(1)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.transport == "udp" else None
    if udp is not None:
        udp.bind((args.host, args.port + 1))
    detail = f", UDP {args.port + 1}" if udp is not None else " (control and motion)"
    print(f"Listening: TCP {args.host}:{args.port}{detail}", flush=True)
    latest, stop = LatestValue(), threading.Event()
    worker, record, control = None, None, None
    interrupted, failed = False, False
    stats = {
        "received_packets": 0, "received_bytes": 0, "sequence_gaps": 0,
        "obsolete_packets": 0, "invalid_packets": 0, "rendered_frames": 0,
        "pose_replaced": 0, "tracking": False, "state": "waiting_for_sender", "avatar_id": args.identity,
        "transport": args.transport,
    }
    viewer = TelepresenceViewer(args.host, args.web_port, stats) if args.web_port else None
    if viewer is not None:
        web_host = "localhost" if args.host == "0.0.0.0" else args.host
        print(f"Browser viewer: http://{web_host}:{args.web_port}/ (remote: use receiver IP)", flush=True)
    started = time.perf_counter()
    try:
        connection, peer = listener.accept()
        connection.settimeout(300)
        if args.transport == "tcp":
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        control = ControlChannel(connection)
        stats["state"] = "loading_avatar"
        session = control.receive()
        fingerprints = {
            name: hashlib.sha256((Path(args.assets_dir) / name).read_bytes()).hexdigest() for name in ASSET_FILES
        }
        expected = {"type": "HELLO", "version": VERSION, "profile": PROFILE,
                    "asset_sha256": fingerprints, "expression": "flame_neutral_shapedirs_300_400",
                    "rotation": "axis_angle_radians", "translation": "multihmr_camera_pelvis_meters"}
        mismatch = [key for key, value in expected.items() if session.get(key) != value]
        if session.get("transport", "udp") != args.transport:
            mismatch.append("transport")
        if mismatch:
            control.send({"type": "ERROR", "mismatch": mismatch})
            raise ValueError(f"Incompatible session fields: {mismatch}")

        torch._dynamo.config.disable = True
        PartialState()
        torch.cuda.set_device(torch.device(args.device))

        # Estimate the receiver's fixed identity shape once from its own references.
        references = sorted(Path(args.identity_dir).glob(f"{args.identity}_*.png"))
        images = np.stack([np.asarray(Image.open(path).convert("RGB")) for path in references])
        shape_estimator = PoseEstimator(str(args.assets_dir), device=args.device)
        identity_betas = shape_estimator(images[0]).beta
        del shape_estimator
        betas = torch.as_tensor(identity_betas, dtype=torch.float32, device=args.device).unsqueeze(0)

        model = wrap_model_hub(ModelHumanA4OLRM).from_pretrained(args.model).to(args.device)
        model.eval()
        images = torch.from_numpy(images / 255.0).permute(0, 3, 1, 2).float().to(args.device)
        (gs_model_list, query_points, neutral_transform, gs_hidden_features,
         image_latents, motion_emb, pos_emb) = model.reconstruct_avatar(images.unsqueeze(0), betas=betas)
        frame_params = {"betas": betas, "transform_mat_neutral_pose": neutral_transform}
        output_rgb = None
        if args.record_dir:
            args.record_dir.mkdir(parents=True, exist_ok=True)
            record = (args.record_dir / "receiver.jsonl").open("x")
            record.write(json.dumps({
                "session": session, "avatar_id": args.identity, "betas": identity_betas.tolist(),
                "model": args.model, "fp16_decoding": True,
            }) + "\n")
        connection.settimeout(5)
        control.send({
            "type": "READY", "session_id": session["session_id"],
            "transport": args.transport, "udp_port": args.port + 1 if udp is not None else None,
            "avatar_id": args.identity,
        })
        worker = threading.Thread(
            target=receive_updates, args=(control, udp, session, latest, stop, stats), daemon=True,
        )
        worker.start()
        print(f"READY: avatar cached on {args.device}; sender={peer[0]}", flush=True)
        started = time.perf_counter()
        stats["last_received_us"] = time.monotonic_ns() // 1000
        stats["stream_started_us"] = stats["last_received_us"]
        stats["state"] = "waiting_for_motion"
        report_at = started + 2
        status_text = "Waiting for motion"

        # 2. Render only the latest pose while the network worker continues receiving.
        with torch.no_grad():
            while not stop.is_set():
                packet = latest.take()
                if packet is None:
                    if latest.closed:
                        break
                    if not args.headless and cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    if time.monotonic_ns() // 1000 - stats.get("last_received_us", 0) > 500000:
                        stats["tracking"] = False
                        stats["state"] = "motion_timeout"
                        if status_text != "Motion timeout" and not args.headless and stats["rendered_frames"]:
                            cv2.setWindowTitle("GenHolo", "GenHolo - motion timeout")
                        status_text = "Motion timeout"
                    continue
                stats["tracking"] = packet["params"] is not None
                if packet["params"] is None:
                    stats["state"] = "tracking_lost"
                    status_text = "No person detected"
                    print(status_text, flush=True)
                    if not args.headless and stats["rendered_frames"]:
                        cv2.setWindowTitle("GenHolo", f"GenHolo - {status_text}")
                    continue
                render_start = time.perf_counter()
                packet["params"]["betas"] = identity_betas
                motion = prepare_motion_seqs(
                    [packet["params"]], [Bbox(packet["bbox"].tolist(), mode="whwh")], debug_viz=False,
                )
                frame_params.update({
                    key: motion["smplx_params"][key].to(args.device)
                    for key in ["root_pose", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
                                "lhand_pose", "rhand_pose", "trans", "expr"]
                })
                if output_rgb is None:
                    output_rgb = torch.ones(tuple(motion["ori_size"]) + (3,))
                rgbs, _ = model.animation_infer(
                    gs_model_list=gs_model_list, query_points=query_points, smplx_params=frame_params,
                    render_c2ws=motion["render_c2ws"].to(args.device),
                    render_intrs=motion["render_intrs"].to(args.device),
                    render_bg_colors=motion["render_bg_colors"].to(args.device),
                    gs_hidden_features=gs_hidden_features, image_latents=image_latents,
                    motion_emb=motion_emb, pos_emb=pos_emb, offset_list=motion["offset_list"],
                    render_sizes=motion["render_sizes"], output_rgb=output_rgb,
                    infer_output_renderer="neural", empty_cache=False, fp16_decoding=True,
                )
                rgb = (rgbs[0].clamp(0, 1) * 255).to(torch.uint8).numpy()
                render_ms = (time.perf_counter() - render_start) * 1000
                if not args.headless:
                    cv2.imshow("GenHolo", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    status_text = "Tracking"
                    cv2.setWindowTitle("GenHolo", f"GenHolo - frame {packet['frame_id']}")
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                displayed_us = time.monotonic_ns() // 1000
                stats["rendered_frames"] += 1
                stats["pose_replaced"] = latest.replaced
                stats["render_ms"] = render_ms
                stats["last_sequence"] = packet["sequence"]
                stats["last_frame_id"] = packet["frame_id"]
                stats["state"] = "streaming"
                stats["render_fps"] = stats["rendered_frames"] / (time.perf_counter() - started)
                offset = stats.get("clock_offset_us")
                stats["estimated_capture_to_present_ms"] = (
                    (displayed_us - packet["capture_us"] - offset) / 1000 if offset is not None else None
                )
                stats["gpu_allocated_mb"] = torch.cuda.memory_allocated(args.device) / 1e6
                stats["gpu_reserved_mb"] = torch.cuda.memory_reserved(args.device) / 1e6
                if viewer is not None:
                    viewer.publish(rgb)
                if record is not None:
                    Image.fromarray(rgb).save(args.record_dir / f"frame_{packet['frame_id']:06d}.png")
                    record.write(json.dumps({
                        "sequence": packet["sequence"], "frame_id": packet["frame_id"],
                        "capture_us": packet["capture_us"], "received_us": packet["received_us"],
                        "present_us": displayed_us, **stats,
                    }) + "\n")
                    record.flush()
                if time.perf_counter() >= report_at:
                    print(json.dumps(stats), flush=True)
                    report_at = time.perf_counter() + 2
    except KeyboardInterrupt:
        interrupted = True
    except Exception as error:
        failed = True
        stats["error"] = str(error)
        raise
    finally:
        stop.set()
        latest.close()
        if worker is not None and worker.is_alive():
            try:
                control.send({"type": "STOP"})
            except OSError:
                pass  # A sender that has already disconnected cannot receive STOP.
        if control is not None:
            control.close()
        if worker is not None:
            worker.join(timeout=2)
        if udp is not None:
            udp.close()
        listener.close()
        if record is not None:
            record.close()
        if not args.headless:
            cv2.destroyAllWindows()
        stats["receiver_finished"] = True
        stats["stream_ended_us"] = time.monotonic_ns() // 1000
        stats["state"] = "error" if failed else "finished"
        print(json.dumps(stats), flush=True)
        if viewer is not None:
            try:
                if not interrupted and not failed:
                    print("Stream finished; browser view remains available. Press Ctrl-C to stop.", flush=True)
                    while True:
                        time.sleep(1)
            except KeyboardInterrupt:
                pass
            finally:
                viewer.close()
