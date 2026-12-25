"""Run the original BEVFusion camera-only model on the prepared frames.

PYTHONPATH must point to mit-han-lab/bevfusion, so that its mmdet3d is imported.
"""
import argparse
import os
from pathlib import Path

import mmdet3d
import torch
from bridgeta_common import WEIGHTS, empty_masks, load_config, to_device
from mmcv.runner import load_checkpoint

from mmdet3d.models import build_model


def main():
    """Save one map tensor per frame below <work>/reference."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    source = Path(os.environ["BEVFUSION_DIR"])
    if source not in Path(mmdet3d.__file__).parents:
        raise RuntimeError(f"wrong mmdet3d: {mmdet3d.__file__}")
    cfg = load_config(source / "configs/nuscenes/seg/camera-bev256d2.yaml")
    cfg.model.encoders.camera.backbone.init_cfg = None
    model = build_model(cfg.model)
    load_checkpoint(model, str(WEIGHTS / "camera-only-seg.pth"), map_location="cpu", strict=True)
    # At this commit the model passes the metas as an extra positional argument, which
    # LSSTransform does not accept (BridgeTA passes them by name). LSS does not use them.
    transform = model.encoders["camera"]["vtransform"]
    forward = transform.forward
    transform.forward = lambda *inputs: forward(*inputs[:-1])
    model.cuda().eval()
    out = args.work / "reference"
    out.mkdir(exist_ok=True)
    count = 0
    for path in sorted((args.work / "frames").glob("*.pt")):
        batch = to_device(torch.load(path))
        with torch.no_grad():
            result = model(**batch, gt_masks_bev=empty_masks())
        torch.save(result[0]["masks_bev"], out / path.name)
        count += 1
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[reference] original BEVFusion camera-only: {params:.2f} M, {count} frames")


if __name__ == "__main__":
    main()
