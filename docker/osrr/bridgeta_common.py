"""Shared helpers of the BridgeTA checks: config, inputs and checkpoints."""
import copy
import math
import os
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from torchpack.utils.config import configs

from mmdet3d.utils import recursive_eval

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/nuscenes/seg/BridgeTA.yaml"
WEIGHTS = Path(os.environ.get("WEIGHTS_DIR", "/weights"))
NUSCENES = Path(os.environ.get("NUSCENES_DIR", "/nuscenes"))
MATRICES = (
    "camera2ego", "lidar2ego", "lidar2camera", "lidar2image", "camera_intrinsics",
    "camera2lidar", "img_aug_matrix", "lidar_aug_matrix",
)


def load_config(path=CONFIG):
    """Read a config the way tools/test.py does."""
    configs.clear()
    configs.load(str(path), recursive=True)
    return Config(copy.deepcopy(recursive_eval(configs)), filename=str(path))


def set_checkpoints(cfg, teacher, student):
    """Replace the placeholder paths of the released config."""
    swin = str(WEIGHTS / "swint-nuimages-pretrained.pth")
    cfg.model.encoders.camera.backbone.init_cfg.checkpoint = swin
    cfg.model.encoders_student.camera.backbone.init_cfg.checkpoint = swin
    cfg.model.teacher_ckpt_path = str(teacher)
    cfg.model.student_ckpt_path = str(student)
    return cfg


def synthetic_frame(size=(256, 704), points=20000, seed=0):
    """Random images and points with six cameras in a ring; no real data."""
    rng = np.random.RandomState(seed)
    height, width = size
    intrinsics = np.eye(4, dtype=np.float32)
    intrinsics[0, 0] = intrinsics[1, 1] = 560.0
    intrinsics[0, 2], intrinsics[1, 2] = width / 2, height / 2
    camera2lidar = []
    for k in range(6):
        yaw = math.radians(60.0 * k)
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 0], pose[:3, 1], pose[:3, 2] = right, [0, 0, -1], forward
        pose[:3, 3] = forward
        camera2lidar.append(pose)
    camera2lidar = np.stack(camera2lidar)
    lidar2camera = np.linalg.inv(camera2lidar).astype(np.float32)
    cloud = rng.uniform(
        [-50, -50, -4, 0, 0], [50, 50, 2, 255, 0.4], size=(points, 5)
    ).astype(np.float32)
    eye = np.eye(4, dtype=np.float32)
    return {
        "img": torch.from_numpy(rng.randn(1, 6, 3, height, width).astype(np.float32)),
        "points": [torch.from_numpy(cloud)],
        "camera2ego": torch.from_numpy(camera2lidar)[None],
        "lidar2ego": torch.from_numpy(eye)[None],
        "lidar2camera": torch.from_numpy(lidar2camera)[None],
        "lidar2image": torch.from_numpy(intrinsics @ lidar2camera)[None],
        "camera_intrinsics": torch.from_numpy(np.stack([intrinsics] * 6))[None],
        "camera2lidar": torch.from_numpy(camera2lidar)[None],
        "img_aug_matrix": torch.from_numpy(np.stack([eye] * 6))[None],
        "lidar_aug_matrix": torch.from_numpy(eye)[None],
        "metas": [{"token": "synthetic"}],
    }


def sample_to_batch(sample):
    """Turn one item of the nuScenes pipeline into a batch of one."""
    batch = {key: sample[key].data[None].float() for key in MATRICES}
    batch["img"] = sample["img"].data[None]
    batch["points"] = [sample["points"].data]
    batch["metas"] = [sample["metas"].data]
    return batch


def to_device(batch, device="cuda"):
    """Copy a batch to the device; the originals are left untouched."""
    out = {}
    for key, value in batch.items():
        if key == "metas":
            out[key] = value
        elif isinstance(value, list):
            out[key] = [item.clone().to(device) for item in value]
        else:
            out[key] = value.clone().to(device)
    return out


def empty_masks(device="cuda", classes=6):
    """The model copies gt_masks_bev to its output; there is no ground truth here."""
    return torch.zeros(1, classes, 200, 200, dtype=torch.long, device=device)
