"""Estimate one person's motion with Multi-HMR and stream it to a LAN receiver."""

import argparse
import hashlib
import json
import secrets
import socket
import threading
import time
from pathlib import Path

import cv2
import torch

from engine.pose_estimation.pose_estimator import PoseEstimator
from engine.telepresence import (
    ASSET_FILES,
    PROFILE,
    VERSION,
    ControlChannel,
    LatestValue,
    encode_motion,
)
from engine.telepresence_viewer import TelepresenceViewer


def capture_frames(capture, latest, stop, max_frames, fps, is_video, loop=False):
    """Capture the newest frame, optionally rewinding a video while preserving its pacing."""
    start = time.monotonic()
    try:
        frame_id = 0
        while not stop.is_set() and (not max_frames or frame_id < max_frames):
            if is_video and stop.wait(max(0, start + frame_id / fps - time.monotonic())):
                break
            success, frame = capture.read()
            if not success and is_video and loop:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = capture.read()
            if not success:
                break
            latest.put((frame_id, time.monotonic_ns() // 1000, frame))
            frame_id += 1
        latest.close()
    except Exception as error:
        latest.close(error)


def exchange_status(control, latest, stop, status):
    """Measure RTT and estimate receiver clock offset using four monotonic timestamps."""
    try:
        while not stop.is_set():
            t0 = time.monotonic_ns() // 1000
            control.send({
                "type": "PING", "t0": t0, "clock_offset_us": status.get("clock_offset_us"),
                "rtt_ms": status.get("rtt_ms"), "sender": status.get("sender", {}),
            })
            message = control.receive()
            t3 = time.monotonic_ns() // 1000
            if message["type"] == "STOP":
                stop.set()
                break
            if message["type"] != "PONG" or message["t0"] != t0:
                raise ValueError("Unexpected control reply")
            rtt = (t3 - t0) - (message["t2"] - message["t1"])
            offset = ((message["t1"] - t0) + (message["t2"] - t3)) / 2
            if rtt < status.get("best_rtt_us", float("inf")):
                status.update(best_rtt_us=rtt, clock_offset_us=offset)
            status["rtt_ms"] = rtt / 1000
            status["receiver"] = message["stats"]
            stop.wait(1)
    except (OSError, ConnectionError, ValueError) as error:
        if not stop.is_set():
            latest.close(error)
            stop.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="0", help="Webcam index or video path")
    parser.add_argument("--receiver", default="127.0.0.1", help="Receiver IPv4 address or hostname")
    parser.add_argument("--port", type=int, default=5555, help="Receiver TCP control port")
    parser.add_argument("--transport", choices=["udp", "tcp"], default="udp", help="Motion transport")
    parser.add_argument("--device", default="cuda:0", help="Multi-HMR device")
    parser.add_argument("--assets_dir", default="pretrained_models/human_model_files", type=Path, 
                        help="Human-model asset directory")
    parser.add_argument("--max-frames", type=int, default=0, help="Capture limit; zero reads until stopped")
    parser.add_argument("--replay-all", action="store_true", help="Process every video frame without pacing")
    parser.add_argument("--loop", action="store_true", help="Repeat a video until stopped or max-frames")
    parser.add_argument("--debug_window", action="store_true", help="Show a sender debug webpage")
    parser.add_argument("--debug_port", type=int, default=8081, help="Sender debug HTTP port")
    parser.add_argument("--debug_overlay_smplx", action="store_true", help="Overlay SMPL-X / FLAME on input")
    parser.add_argument("--record-dir", type=Path, help="Record packet metadata and parameters")
    args = parser.parse_args()
    source = int(args.input) if args.input.isdecimal() else args.input
    if args.replay_all and isinstance(source, int):
        parser.error("--replay-all requires a video file")
    if args.loop and isinstance(source, int):
        parser.error("--loop requires a video file")
    args.debug_window = args.debug_window or args.debug_overlay_smplx

    torch._dynamo.config.disable = True
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera/video: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    success, first_frame = capture.read()
    if not success:
        raise RuntimeError("The input has no readable frame")
    height, width = first_frame.shape[:2]
    if not isinstance(source, int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    status = {
        "state": "loading_estimator", "avatar_id": None, "preview_frames": 0,
        "processed_frames": 0, "sent_packets": 0, "sent_bytes": 0, "source_fps": fps,
        "overlay_smplx": args.debug_overlay_smplx,
        "transport": args.transport,
    }
    viewer = TelepresenceViewer("0.0.0.0", args.debug_port, status, "sender") if args.debug_window else None
    if viewer is not None:
        viewer.publish(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB))
        status["preview_frames"] = 1
        print(f"Sender debug: http://localhost:{args.debug_port}/ (remote: use sender IP)", flush=True)

    # 1. Load Multi-HMR for motion estimation independently of the receiver's identity.
    estimator = PoseEstimator(str(args.assets_dir), device=args.device)
    fingerprints = {
        name: hashlib.sha256((args.assets_dir / name).read_bytes()).hexdigest() 
        for name in ASSET_FILES
    }
    session = {
        "type": "HELLO", "version": VERSION, "profile": PROFILE, "transport": args.transport,
        "session_id": secrets.randbits(64),
        "rotation": "axis_angle_radians", "translation": "multihmr_camera_pelvis_meters",
        "expression": "flame_neutral_shapedirs_300_400", "asset_sha256": fingerprints,
        "source_size_wh": [width, height],
        "padded_size_wh": [round(width * (1 + estimator.pad_ratio)), round(height * (1 + estimator.pad_ratio))],
        "pad_ratio": estimator.pad_ratio, "source_fps": fps, "loop": args.loop,
        "source_frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }

    # 2. Negotiate the receiver's cached avatar before advancing the video or webcam.
    status["state"] = "waiting_for_receiver"
    connection = socket.create_connection((args.receiver, args.port), timeout=300)
    if args.transport == "tcp":
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    control = ControlChannel(connection)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.transport == "udp" else None
    latest, stop = LatestValue(), threading.Event()
    interrupted, failed = False, False
    record = None
    workers = []
    sequence = 0
    started = time.perf_counter()
    bytes_sent = 0
    try:
        control.send(session)
        ready = control.receive()
        if (ready["type"] != "READY" or ready["session_id"] != session["session_id"]
                or ready.get("transport", "udp") != args.transport):
            raise ValueError(f"Receiver rejected session: {ready}")
        status["avatar_id"] = ready["avatar_id"]
        connection.settimeout(5)
        destination = (connection.getpeername()[0], ready["udp_port"]) if udp is not None else None
        print(f"READY: {args.transport.upper()} {destination or connection.getpeername()}, "
              f"avatar={status['avatar_id']}, profile={PROFILE}", flush=True)
        if args.record_dir:
            args.record_dir.mkdir(parents=True, exist_ok=True)
            record = (args.record_dir / "sender.jsonl").open("x")
            record.write(json.dumps({"session": session}) + "\n")
        worker = threading.Thread(target=exchange_status, args=(control, latest, stop, status), daemon=True)
        workers.append(worker)
        worker.start()
        if not args.replay_all:
            worker = threading.Thread(
                target=capture_frames,
                args=(capture, latest, stop, args.max_frames, fps, not isinstance(source, int), args.loop),
                daemon=True,
            )
            workers.append(worker)
            worker.start()
        started = time.perf_counter()
        status["stream_started_us"] = time.monotonic_ns() // 1000
        report_at = started + 2
        frame_id = 0
        last_send = 0

        # 3. Estimate one current frame and transmit a self-contained motion update.
        while not stop.is_set():
            if args.replay_all:
                if args.max_frames and frame_id >= args.max_frames:
                    break
                success, frame = capture.read()
                if not success and args.loop:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    success, frame = capture.read()
                if not success:
                    break
                captured = (frame_id, time.monotonic_ns() // 1000, frame)
                frame_id += 1
            else:
                captured = latest.take()
                if captured is None:
                    if latest.closed:
                        break
                    continue
            source_id, capture_us, frame = captured
            if frame.shape[:2] != (height, width):
                raise ValueError("Input resolution changed; restart the session")
            estimate_start = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            params, bbox = estimator.estimate_motion(rgb)
            estimate_ms = (time.perf_counter() - estimate_start) * 1000
            bounds = None if bbox is None else bbox.to_whwh().get_box()
            data = encode_motion(params, bounds, session["session_id"], sequence, capture_us, source_id)
            if stop.wait(max(0, last_send + 1 / 30 - time.monotonic())):
                break
            if udp is None:
                control.send(data)
            else:
                udp.sendto(data, destination)
            last_send = time.monotonic()
            bytes_sent += len(data) + (4 if udp is None else 0)
            if record is not None:
                record.write(json.dumps({
                    "sequence": sequence, "frame_id": source_id, "capture_us": capture_us,
                    "estimate_ms": estimate_ms, "bbox": bounds,
                    "params": None if params is None else {
                        key: value.tolist() if hasattr(value, "tolist") else value
                        for key, value in params.items()
                    },
                }) + "\n")
                record.flush()
            sequence += 1
            status["sender"] = {
                "estimate_ms": estimate_ms, "updates_fps": sequence / (time.perf_counter() - started),
                "capture_replaced": latest.replaced,
            }
            if viewer is not None:
                overlay_start = time.perf_counter()
                if args.debug_overlay_smplx and params is not None:
                    rgb = estimator.render_motion_overlay(rgb, params)
                status.update({
                    "state": "streaming" if params is not None else "tracking_lost",
                    "processed_frames": sequence, "sent_packets": sequence, "sent_bytes": bytes_sent,
                    "estimate_ms": estimate_ms, "capture_replaced": latest.replaced,
                    "last_sequence": sequence - 1, "last_frame_id": source_id, "last_received_us": capture_us,
                    "source_frame_index": source_id % session["source_frame_count"]
                    if session["source_frame_count"] > 0 else source_id,
                    "completed_loops": source_id // session["source_frame_count"]
                    if session["source_frame_count"] > 0 else 0,
                    "debug_overlay_ms": (time.perf_counter() - overlay_start) * 1000
                    if args.debug_overlay_smplx and params is not None else 0,
                    "preview_age_ms": (time.monotonic_ns() // 1000 - capture_us) / 1000,
                    "gpu_allocated_mb": torch.cuda.memory_allocated(args.device) / 1e6
                    if args.device.startswith("cuda") else None,
                })
                viewer.publish(rgb)
                status["preview_frames"] += 1
            if time.perf_counter() >= report_at:
                elapsed = time.perf_counter() - started
                print(json.dumps({
                    "sent": sequence, "updates_fps": sequence / elapsed, "estimate_ms": estimate_ms,
                    "kbps": bytes_sent * 8 / elapsed / 1000, "capture_replaced": latest.replaced,
                    "rtt_ms": status.get("rtt_ms"), "receiver": status.get("receiver"),
                    "gpu_allocated_mb": (
                        torch.cuda.memory_allocated(args.device) / 1e6
                        if args.device.startswith("cuda") else None
                    ),
                    "gpu_reserved_mb": (
                        torch.cuda.memory_reserved(args.device) / 1e6
                        if args.device.startswith("cuda") else None
                    ),
                }), flush=True)
                report_at = time.perf_counter() + 2
        if latest.error is not None:
            raise RuntimeError("Sender worker failed") from latest.error
        if not stop.is_set():
            control.send({"type": "END", "sent_packets": sequence})
            stop.wait(0.5)
    except KeyboardInterrupt:
        interrupted = True
        control.send({"type": "END", "sent_packets": sequence})
    except Exception as error:
        failed = True
        status["error"] = str(error)
        raise
    finally:
        stop.set()
        latest.close()
        control.close()
        for worker in workers:
            worker.join(timeout=2)
        capture.release()
        if udp is not None:
            udp.close()
        if record is not None:
            record.close()
        elapsed = time.perf_counter() - started
        print(json.dumps({
            "sender_finished": True, "sent": sequence, "seconds": elapsed,
            "kbps": bytes_sent * 8 / max(elapsed, 1e-6) / 1000, "capture_replaced": latest.replaced,
        }), flush=True)
        status["stream_ended_us"] = time.monotonic_ns() // 1000
        status["state"] = "error" if failed else "finished"
        if viewer is not None:
            try:
                if not interrupted and not failed:
                    print("Sender finished; debug page remains available. Press Ctrl-C to stop.", flush=True)
                    while True:
                        time.sleep(1)
            except KeyboardInterrupt:
                pass
            finally:
                viewer.close()
