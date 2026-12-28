# -*- coding: utf-8 -*-
# @Organization  : Tongyi Lab, Alibaba
# @Author        : Lingteng Qiu
# @Email         : 220019047@link.cuhk.edu.cn
# @Time          : 2025-08-31 10:02:15
# @Function      : Multi-HMR motion estimation and SMPL-X/FLAME overlays for images and videos

import argparse
import json
import sys
from pathlib import Path

import cv2
import torch
from tqdm import tqdm

sys.path.append("./")

from engine.pose_estimation.pose_estimator import PoseEstimator


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate Multi-HMR motion without a telepresence receiver")
    parser.add_argument("-i", "--input", nargs="+", required=True, type=Path, help="Image or video paths")
    parser.add_argument("--output-dir", type=Path, default="debug/multihmr_webcam", help="Output directory")
    parser.add_argument("--assets-dir", type=Path, default="pretrained_models/human_model_files", help="Assets")
    parser.add_argument("--device", default="cuda:0", help="Inference device; visualization requires CUDA")
    parser.add_argument("--save-viz", action="store_true", help="Save SMPL-X/FLAME overlays")
    parser.add_argument("--full-body", action="store_true", help="Append a full-body view; implies --save-viz")
    parser.add_argument("--max-frames", type=int, default=0, help="Frames per input; zero processes all frames")
    args = parser.parse_args()
    args.save_viz = args.save_viz or args.full_body
    if args.max_frames < 0:
        parser.error("--max-frames must be nonnegative")
    if args.save_viz and not args.device.startswith("cuda"):
        parser.error("--save-viz requires CUDA for the existing mesh renderer")

    # 1. Load Multi-HMR once for all inputs.
    torch._dynamo.config.disable = True
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))
    pose_estimator = PoseEstimator(str(args.assets_dir), device=args.device)

    for source in args.input:
        is_image = source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        capture, writer = None, None
        if is_image:
            frame = cv2.imread(str(source))
            assert frame is not None, f"Cannot read image: {source}"
            fps, frame_count = 1.0, 1
        else:
            capture = cv2.VideoCapture(str(source))
            success, frame = capture.read()
            assert success, f"Cannot read video: {source}"
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        output_dir = args.output_dir / source.stem
        output_dir.mkdir(parents=True)  # Keep existing experimental outputs intact.
        frame_id, detected = 0, 0
        total = min(frame_count, args.max_frames) if args.max_frames else frame_count
        progress = tqdm(total=total, desc=source.name)
        try:
            if args.save_viz and not is_image:
                height, width = frame.shape[:2]
                render_width = width * 2 if args.full_body else width
                writer = cv2.VideoWriter(
                    str(output_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (render_width, height),
                )
                assert writer.isOpened(), f"Cannot open video writer: {output_dir}"

            # 2. Estimate every frame and retain explicit tracking-loss records.
            with (output_dir / "motion.jsonl").open("x") as record:
                while frame is not None and (not args.max_frames or frame_id < args.max_frames):
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    params, bbox = pose_estimator.estimate_motion(rgb)
                    record.write(json.dumps({
                        "frame_id": frame_id, "time_sec": frame_id / fps,
                        "bbox": None if bbox is None else bbox.to_whwh().get_box(),
                        "params": None if params is None else {
                            key: value.tolist() if hasattr(value, "tolist") else value
                            for key, value in params.items()
                        },
                    }, allow_nan=False) + "\n")
                    detected += params is not None

                    # 3. Save the camera-aligned SMPL-X/FLAME overlay at the source frame rate.
                    if args.save_viz:
                        if params is not None:
                            rgb = pose_estimator.render_motion_overlay(rgb, params, full_body=args.full_body)
                            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        else:
                            cv2.putText(frame, "No person detected", (20, 40),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                            if args.full_body:
                                frame = cv2.copyMakeBorder(
                                    frame, 0, 0, 0, frame.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255),
                                )
                        if is_image:
                            assert cv2.imwrite(str(output_dir / "overlay.png"), frame)
                        else:
                            writer.write(frame)
                    frame_id += 1
                    progress.update()
                    if is_image:
                        break
                    success, frame = capture.read()
                    if not success:
                        break
        finally:
            progress.close()
            if writer is not None:
                writer.release()
            if capture is not None:
                capture.release()
        print(f"{source.name}: detected {detected}/{frame_id} frames; saved to {output_dir}", flush=True)
