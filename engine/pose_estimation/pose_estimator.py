# -*- coding: utf-8 -*-
# @Organization  : Tongyi Lab, Alibaba
# @Author        : Lingteng Qiu
# @Email         : 220019047@link.cuhk.edu.cn
# @Time          : 2025-08-31 10:02:15
# @Function      : SMPL-X pose estimation model

import os
import pdb
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from engine.ouputs import BaseOutput
from engine.pose_estimation.model import Model

IMG_NORM_MEAN = [0.485, 0.456, 0.406]
IMG_NORM_STD = [0.229, 0.224, 0.225]


@dataclass
class SMPLXOutput(BaseOutput):
    beta: np.ndarray
    is_full_body: bool


def normalize_rgb_tensor(img, imgenet_normalization=True):
    img = img / 255.0
    if imgenet_normalization:
        img = (
            img - torch.tensor(IMG_NORM_MEAN, device=img.device).view(1, 3, 1, 1)
        ) / torch.tensor(IMG_NORM_STD, device=img.device).view(1, 3, 1, 1)
    return img


def load_model(ckpt_path, model_path, device=torch.device("cuda")):
    """Open a checkpoint, build Multi-HMR using saved arguments, load the model weigths."""
    # Model

    assert os.path.isfile(ckpt_path), f"{ckpt_path} not found"

    # Load weights
    ckpt = torch.load(ckpt_path, map_location=device)

    # Get arguments saved in the checkpoint to rebuild the model
    kwargs = {}
    for k, v in vars(ckpt["args"]).items():
        kwargs[k] = v
    print(ckpt["args"].img_size)
    # Build the model.
    if isinstance(ckpt["args"].img_size, list):
        kwargs["img_size"] = ckpt["args"].img_size[0]
    else:
        kwargs["img_size"] = ckpt["args"].img_size
    kwargs["smplx_dir"] = model_path
    print("Loading model...")
    model = Model(**kwargs).to(device)
    print("Model loaded")
    # Load weights into model.
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.output_mesh = False
    model.eval()
    return model


def inverse_perspective_projection(points, K, distance):
    """
    This function computes the inverse perspective projection of a set of points given an estimated distance.
    Input:
        points (bs, N, 2): 2D points
        K (bs,3,3): camera intrinsics params
        distance (bs, N, 1): distance in the 3D world
    Similar to:
        - pts_l_norm = cv2.undistortPoints(np.expand_dims(pts_l, axis=1), cameraMatrix=K_l, distCoeffs=None)
    """
    # Apply camera intrinsics
    points = torch.cat([points, torch.ones_like(points[..., :1])], -1)
    points = torch.einsum("bij,bkj->bki", torch.inverse(K), points)

    # Apply perspective distortion
    if distance is None:
        return points
    points = points * distance
    return points


class PoseEstimator:
    def __init__(self, model_path, device="cuda"):
        self.device = torch.device(device)
        self.model_path = Path(model_path)
        self.expression_mapping = None
        self.mhmr_model = load_model(
            os.path.join(model_path, "pose_estimate", "multiHMR_896_L.pt"),
            model_path=model_path,
            device=self.device,
        )
        self.pad_ratio = 0.2
        self.img_size = 896
        self.fov = 60

    def to(self, device):
        self.device = device
        self.mhmr_model.to(device)
        return self

    def get_camera_parameters(self):
        K = torch.eye(3)
        # Get focal length.
        focal = self.img_size / (2 * np.tan(np.radians(self.fov) / 2))
        K[0, 0], K[1, 1] = focal, focal

        K[0, -1], K[1, -1] = self.img_size // 2, self.img_size // 2

        # Add batch dimension
        K = K.unsqueeze(0).to(self.device)
        return K

    def img_center_padding(self, img_np):

        ori_w, ori_h = img_np.shape[:2]

        w = round((1 + self.pad_ratio) * ori_w)
        h = round((1 + self.pad_ratio) * ori_h)

        img_pad_np = np.zeros((w, h, 3), dtype=np.uint8)
        offset_h, offset_w = (w - img_np.shape[0]) // 2, (h - img_np.shape[1]) // 2
        img_pad_np[
            offset_h : offset_h + img_np.shape[0] :,
            offset_w : offset_w + img_np.shape[1],
        ] = img_np

        return img_pad_np, offset_w, offset_h

    def _preprocess(self, img_np):

        raw_img_size = max(img_np.shape[:2])

        img_tensor = (
            torch.Tensor(img_np).to(self.device).unsqueeze(0).permute(0, 3, 1, 2)
        )

        _, _, h, w = img_tensor.shape
        scale_factor = min(self.img_size / w, self.img_size / h)
        img_tensor = F.interpolate(
            img_tensor, scale_factor=scale_factor, mode="bilinear"
        )

        _, _, h, w = img_tensor.shape
        pad_left = (self.img_size - w) // 2
        pad_top = (self.img_size - h) // 2
        pad_right = self.img_size - w - pad_left
        pad_bottom = self.img_size - h - pad_top
        img_tensor = F.pad(
            img_tensor,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=0,
        )

        resize_img = normalize_rgb_tensor(img_tensor)

        annotation = (
            pad_left,
            pad_top,
            scale_factor,
            self.img_size / scale_factor,
            raw_img_size,
        )

        return resize_img, annotation

    @torch.no_grad()
    def __call__(self, img, is_shape=True):
        # image_tensor H W C
        if isinstance(img, str):
            img_np = np.asarray(Image.open(img).convert("RGB"))
        elif isinstance(img, np.ndarray):
            img_np = img
        else:
            raise ValueError(f"Invalid input type: {type(img)}")

        raw_h, raw_w, _ = img_np.shape
        img_np, offset_w, offset_h = self.img_center_padding(img_np)
        img_tensor, annotation = self._preprocess(img_np)
        K = self.get_camera_parameters()

        with torch.cuda.amp.autocast(enabled=True):
            target_human = self.mhmr_model(
                img_tensor,
                is_training=False,
                nms_kernel_size=int(3),
                det_thresh=0.3,
                K=K,
                idx=None,
                max_dist=None,
            )

        if not is_shape:
            return target_human

        if len(target_human) < 1:
            return SMPLXOutput(
                beta=None,
                is_full_body=False,
            )

        pad_left, pad_top, scale_factor, crop_size, raw_size = annotation

        target_human["loc"] = (
            target_human["loc"] - torch.tensor([pad_left, pad_top], device=self.device)
        ) / scale_factor

        target_human["dist"] = target_human["dist"] / (crop_size / raw_size)

        transl = inverse_perspective_projection(
            target_human["loc"].view(1, 1, -1), K, target_human["dist"].view(1, 1, -1)
        )[0, 0]

        return SMPLXOutput(
            beta=target_human["shape"][0].cpu().numpy(),
            is_full_body=True,
        )

    @torch.no_grad()
    def estimate_motion(self, img):
        """Estimate motion, complete fully out-of-frame legs, and return a source-image mesh bounding box."""
        from core.structures.bbox import Bbox

        raw = self(img, is_shape=False)
        if len(raw) == 0:
            return None, None
        person = int(raw["scores_det"].argmax())
        layer = self.mhmr_model.smpl_layer[f"neutral_{self.mhmr_model.num_betas}"]
        mesh = layer(
            raw["rotvec"][person:person + 1], raw["shape"][person:person + 1],
            raw["loc"][person:person + 1], raw["dist"][person:person + 1], None,
            K=raw["K_det"][person:person + 1], expression=raw["expression"][person:person + 1],
        )

        if self.expression_mapping is None:
            face_ids = np.load(self.model_path / "smplx/SMPL-X__FLAME_vertex_ids.npy")
            with (self.model_path / "flame/FLAME_NEUTRAL.pkl").open("rb") as file:
                flame = pickle.load(file, encoding="latin1")
            flame_dirs = np.asarray(flame["shapedirs"])[:, :, 300:400].reshape(-1, 100)
            smplx_dirs = layer.bm_x.expr_dirs[face_ids].detach().cpu().numpy().reshape(-1, 10)
            # Match facial displacements because LHM++ replaces the SMPL-X expression basis with FLAME.
            mapping = np.linalg.lstsq(flame_dirs.astype(np.float64), smplx_dirs, rcond=None)[0]
            self.expression_mapping = torch.from_numpy(mapping.astype(np.float32))

        height, width = img.shape[:2]
        padded_h, padded_w = round((1 + self.pad_ratio) * height), round((1 + self.pad_ratio) * width)
        scale = min(self.img_size / padded_w, self.img_size / padded_h)
        pad_left = (self.img_size - int(padded_w * scale)) // 2
        pad_top = (self.img_size - int(padded_h * scale)) // 2
        square_offset = torch.tensor([pad_left, pad_top], device=raw["loc"].device)
        image_offset = torch.tensor(
            [(padded_w - width) // 2, (padded_h - height) // 2], device=raw["loc"].device
        )

        # Visibility means inside the original image, not padding; occlusion is not estimated.
        joints = (mesh["j2d"][0] - square_offset) / scale - image_offset
        visible = (
            (joints[:, 0] >= 0) & (joints[:, 0] < width)
            & (joints[:, 1] >= 0) & (joints[:, 1] < height) & (mesh["j3d"][0, :, 2] > 0)
        )
        # SMPL-X indices: head/face, shoulders/arms; pelvis, hips, knees, ankles, feet, toes/heels.
        upper_joints = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 55, 56, 57, 58, 59]
        lower_joints = [0, 1, 2, 4, 5, 7, 8, 10, 11, 60, 61, 62, 63, 64, 65]
        pose = raw["rotvec"][person].clone()
        if visible[upper_joints].any() and not visible[lower_joints].any():
            # Preserve the root camera transform and upper body; replace only the hidden leg chains.
            pose[[1, 2, 4, 5, 7, 8, 10, 11]] = 0
            pose[[1, 2], 0] = -torch.pi / 2  # Hip flexion in SMPL-X local coordinates.
            pose[[4, 5], 0] = torch.pi / 2  # Knee flexion; ankles and feet remain neutral.
            mesh = layer(
                pose.unsqueeze(0), raw["shape"][person:person + 1],
                raw["loc"][person:person + 1], raw["dist"][person:person + 1], None,
                K=raw["K_det"][person:person + 1], expression=raw["expression"][person:person + 1],
            )

        projected = (mesh["v2d"][0] - square_offset) / scale - image_offset
        bounds = torch.cat([projected.amin(0), projected.amax(0)]).float().cpu().numpy()
        bounds[[0, 2]] = np.clip(bounds[[0, 2]], 0, width - 1)
        bounds[[1, 3]] = np.clip(bounds[[1, 3]], 0, height - 1)

        intrinsic = raw["K_det"][person].float().clone()
        intrinsic[:2, 2] -= square_offset
        intrinsic[:2] /= scale
        params = {
            "betas": raw["shape"][person],
            "root_pose": pose[0], "body_pose": pose[1:22],
            "lhand_pose": pose[22:37], "rhand_pose": pose[37:52], "jaw_pose": pose[52],
            "leye_pose": torch.zeros_like(pose[0]), "reye_pose": torch.zeros_like(pose[0]),
            "expr": self.expression_mapping.to(pose.device) @ raw["expression"][person].float(),
            "trans": mesh["transl_pelvis"][0, 0],
            "focal": intrinsic[[0, 1], [0, 1]], "princpt": intrinsic[:2, 2],
            "img_size_wh": torch.tensor([padded_w, padded_h]),
        }
        params = {key: value.detach().float().cpu() for key, value in params.items()}
        params["pad_ratio"] = self.pad_ratio
        return params, Bbox(bounds.tolist(), mode="whwh")

    @torch.no_grad()
    def render_motion_overlay(self, img, params, full_body=False):
        """Overlay SMPL-X/FLAME on the source image and optionally append a full-body upper-left view."""
        from core.models.rendering.smplx import smplx
        from core.models.rendering.smplx.vis_utils import render_mesh

        if not hasattr(self, "debug_smplx_layer"):
            self.debug_smplx_layer = smplx.create(
                str(self.model_path), "smplx", gender="neutral", num_betas=self.mhmr_model.num_betas,
                num_expression_coeffs=100, use_pca=False, flat_hand_mean=True, use_face_contour=False,
            ).to(self.device)
            face_ids = np.load(self.model_path / "smplx/SMPL-X__FLAME_vertex_ids.npy")
            with (self.model_path / "flame/FLAME_NEUTRAL.pkl").open("rb") as file:
                flame = pickle.load(file, encoding="latin1")
            self.debug_smplx_layer.expr_dirs[face_ids] = torch.as_tensor(
                np.asarray(flame["shapedirs"])[:, :, 300:400].copy(), dtype=torch.float32, device=self.device,
            )
        values = {
            key: torch.as_tensor(params[key], dtype=torch.float32, device=self.device).reshape(1, -1)
            for key in ["root_pose", "body_pose", "lhand_pose", "rhand_pose", "jaw_pose",
                        "leye_pose", "reye_pose", "betas", "expr", "trans"]
        }
        output = self.debug_smplx_layer(
            global_orient=values["root_pose"], body_pose=values["body_pose"],
            left_hand_pose=values["lhand_pose"], right_hand_pose=values["rhand_pose"],
            jaw_pose=values["jaw_pose"], leye_pose=values["leye_pose"], reye_pose=values["reye_pose"],
            betas=values["betas"], expression=values["expr"], transl=values["trans"],
        )
        height, width = img.shape[:2]
        padded_w, padded_h = map(int, params["img_size_wh"])
        camera = {
            "focal": params["focal"],
            "princpt": params["princpt"] - torch.tensor([(padded_w - width) // 2, (padded_h - height) // 2]),
        }
        rendered, background = render_mesh(
            output.vertices[0], self.debug_smplx_layer.faces, camera, img,
            return_bg_mask=True, bin_size=None,
        )
        foreground = background[..., 0] == 0
        overlay = img.copy()
        tint = rendered * np.asarray([0.3, 0.8, 1.0], dtype=np.float32)
        overlay[foreground] = np.clip(0.5 * img[foreground] + 0.5 * tint[foreground], 0, 255).astype(np.uint8)

        if full_body:
            from roma import rotvec_to_rotmat

            # View from the person's left (+X), above (+Y), and front (+Z) in SMPL-X coordinates.
            vertices = (output.vertices[0] - output.joints[0, 0]) @ rotvec_to_rotmat(values["root_pose"])[0]
            forward = F.normalize(vertices.new_tensor([-1.0, -1.0, -1.0]), dim=0)
            right = F.normalize(torch.cross(forward, vertices.new_tensor([0.0, 1.0, 0.0]), dim=0), dim=0)
            down = torch.cross(forward, right, dim=0)
            vertices = vertices @ torch.stack([right, down, forward]).T
            vertices = vertices - (vertices.amin(0) + vertices.amax(0)) / 2

            # Fit every vertex into a same-size panel with a 5% margin on each edge.
            focal = max(height, width)
            half_size = vertices.new_tensor([width, height]) * 0.45
            distance = (focal * vertices[:, :2].abs() / half_size - vertices[:, 2:3]).amax()
            distance = torch.maximum(distance, -vertices[:, 2].amin() + 0.1)
            vertices[:, 2] += distance
            camera = {
                "focal": vertices.new_full((2,), focal),
                "princpt": vertices.new_tensor([width / 2, height / 2]),
            }
            rendered = render_mesh(
                vertices, self.debug_smplx_layer.faces, camera, np.full_like(img, 255), bin_size=None,
            )
            overlay = np.concatenate([overlay, np.clip(rendered, 0, 255).astype(np.uint8)], axis=1)
        return overlay

    @torch.no_grad()
    def prepare_motion_video(self, video_path, motion_size=3000, debug_viz=False, frame_ids=None):
        """Estimate video motion and return the prepared motion dictionary and its batched SMPL-X parameters."""
        from decord import VideoReader
        from core.runners.infer.utils import prepare_motion_seqs

        reader = VideoReader(str(video_path))
        frame_ids = list(range(len(reader))) if frame_ids is None else list(frame_ids)
        motion_seqs, bbox_list, valid_ids = [], [], []
        for frame_id in tqdm(frame_ids[:motion_size]):
            params, bbox = self.estimate_motion(reader[frame_id].asnumpy())
            if params is None:
                continue
            motion_seqs.append(params)
            bbox_list.append(bbox)
            valid_ids.append(frame_id)

        motion_seqs = prepare_motion_seqs(
            motion_seqs, bbox_list, motion_size=motion_size, debug_viz=debug_viz,
        )
        motion_seqs["frame_ids"] = valid_ids
        motion_seqs["bbox_list"] = bbox_list
        return motion_seqs, motion_seqs["smplx_params"]


if __name__ == "__main__":
    img_path = "/home/qing/code/LHM/LHM/example_data/demo_data/imgs_png/00001.png"
    model_path = (
        "/home/qing/code/LHM/data_preprocess/HumanVideoProcessing/tmp/smplx_models"
    )
    pose_estimator = PoseEstimator(model_path)
    img_np = np.asarray(Image.open(img_path).convert("RGB"))
    output = pose_estimator(img_np)
    print(output)
