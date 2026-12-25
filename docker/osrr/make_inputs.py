"""Prepare frames and checkpoints for the checks (runs with the BridgeTA code)."""
import argparse
import os
import sys
from pathlib import Path

import torch
from bridgeta_common import (
    NUSCENES, ROOT, WEIGHTS, load_config, sample_to_batch, set_checkpoints, synthetic_frame,
)

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.models.fusion_models.BridgeTA import BridgeTA


def make_checkpoints(work):
    """camera-only-seg.pth with student prefixes, and a random stand-in teacher."""
    source = torch.load(WEIGHTS / "camera-only-seg.pth", map_location="cpu")
    state = source.get("state_dict", source)
    renamed = {}
    for key, value in state.items():
        head, rest = key.split(".", 1)
        renamed[f"{head}_student.{rest}"] = value
    torch.save({"state_dict": renamed}, work / "student.pth")

    # BridgeTA always reads both checkpoints, so skip that step once to get a teacher
    torch.manual_seed(0)
    cfg = set_checkpoints(load_config(), "unused", "unused")
    original = BridgeTA.init_weights_distill
    BridgeTA.init_weights_distill = lambda self, *paths: None
    try:
        model = build_model(cfg.model)
    finally:
        BridgeTA.init_weights_distill = original
    parts = ("encoders.", "fuser.", "decoder.", "heads.")
    teacher = {k: v for k, v in model.state_dict().items() if k.startswith(parts)}
    torch.save({"state_dict": teacher}, work / "teacher_random.pth")
    print(f"[prepare] student.pth: {len(renamed)} tensors of BEVFusion's camera-only-seg.pth")
    print(f"[prepare] teacher_random.pth: {len(teacher)} tensors, STAND-IN (random weights)")


def make_frames(work, limit):
    """Run the released test pipeline on nuScenes mini, without the map ground truth."""
    frames = work / "frames"
    frames.mkdir(exist_ok=True)
    torch.save(synthetic_frame(), frames / "synthetic.pt")
    if not (NUSCENES / "v1.0-mini").is_dir():
        print("[prepare] no nuScenes mini found: synthetic input only")
        return
    data = work / "nuscenes"
    data.mkdir(exist_ok=True)
    for name in ("maps", "samples", "sweeps", "v1.0-mini"):
        if not (data / name).exists():
            os.symlink(NUSCENES / name, data / name)
    sys.path.insert(0, str(ROOT / "tools"))
    from data_converter.nuscenes_converter import create_nuscenes_infos

    create_nuscenes_infos(str(data), "nuscenes", version="v1.0-mini")
    test = load_config().data.test
    test.dataset_root = f"{data}/"
    test.ann_file = str(data / "nuscenes_infos_val.pkl")
    test.pipeline = [s for s in test.pipeline if s["type"] != "LoadBEVSegmentation"]
    test.pipeline[-1]["keys"] = [k for k in test.pipeline[-1]["keys"] if k != "gt_masks_bev"]
    dataset = build_dataset(test)
    step = max(1, len(dataset) // limit)
    picked = list(range(0, len(dataset), step))[:limit]
    for index in picked:
        batch = sample_to_batch(dataset[index])
        info = dataset.data_infos[index]
        batch["metas"][0] = {
            "token": info["token"],
            "location": info["location"],
            "lidar2ego": [info["lidar2ego_translation"], info["lidar2ego_rotation"]],
            "ego2global": [info["ego2global_translation"], info["ego2global_rotation"]],
        }
        torch.save(batch, frames / f"mini_{index:03d}.pt")
    print(f"[prepare] {len(picked)} of the {len(dataset)} nuScenes mini_val frames")


def main():
    """Write everything below --work."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=27)
    args = parser.parse_args()
    make_checkpoints(args.work)
    make_frames(args.work, args.frames)


if __name__ == "__main__":
    main()
