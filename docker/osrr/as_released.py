"""What happens with the files exactly as released. Printed as findings, no verdict."""
import argparse
from pathlib import Path

import torch
from bridgeta_common import (
    WEIGHTS, empty_masks, load_config, set_checkpoints, synthetic_frame, to_device,
)

from mmdet3d.models import build_model


def attempt(label, cfg):
    """Build the model and print the error, if any."""
    try:
        build_model(cfg.model)
        print(f"[as released] {label}: model built")
    except Exception as error:  # the type is part of the finding
        print(f"[as released] {label}: {type(error).__name__}: {str(error)[:200]}")


def compare_teacher(model):
    """Which tensors of the public bevfusion-seg.pth fit the teacher of the config."""
    public = torch.load(WEIGHTS / "bevfusion-seg.pth", map_location="cpu")
    public = public.get("state_dict", public)
    for part in ("encoders.camera", "encoders.lidar", "fuser", "decoder", "heads"):
        own = {k: v for k, v in model.state_dict().items() if k.startswith(part + ".")}
        other = {k: v for k, v in public.items() if k.startswith(part + ".")}
        fits = sum(k in other and other[k].shape == v.shape for k, v in own.items())
        shapes = sum(k in other and other[k].shape != v.shape for k, v in own.items())
        print(f"[as released] bevfusion-seg.pth as teacher, {part}: {fits} of {len(own)} tensors fit, "
              f"{shapes} mis-shaped, {len(set(own) - set(other))} missing, {len(set(other) - set(own))} unexpected")


def frozen_teacher(model):
    """Is the teacher still in eval mode after model.train(), as the runner calls it?"""
    names = ("encoders", "fuser", "decoder", "heads", "heads_ta")
    model.cuda()
    modes = [getattr(model, n).training for n in names]
    model.train()
    after = [getattr(model, n).training for n in names]
    print(f"[as released] teacher/TA training flag after __init__ {modes}, after model.train() {after}")

    def buffers():
        return {f"{n}.{k}": v.clone() for n in names for k, v in getattr(model, n).named_buffers()
                if k.endswith(("running_mean", "running_var"))}

    target = torch.zeros(1, 6, 200, 200, dtype=torch.long, device="cuda")
    before, features = buffers(), []
    hook = model.fuser.register_forward_hook(lambda _m, _i, out: features.append(out.detach().clone()))
    for _ in range(2):
        with torch.no_grad():
            model(**to_device(synthetic_frame()), gt_masks_bev=target)
    now = buffers()
    changed = sum(not torch.equal(before[k], now[k]) for k in before)
    gap = (features[0] - features[2]).abs().mean() / features[0].abs().mean()
    hook.remove()
    print(f"[as released] after two forward passes without any optimizer step {changed} of {len(before)} "
          f"BatchNorm statistics of teacher and TA changed; teacher feature F_fus^T for the same input differs "
          f"by {100 * gap:.1f} % between the passes (drop path)")


def points_shift(model):
    """Does the teacher's camera branch change the points that its LiDAR branch reads next?"""
    batch = to_device(synthetic_frame())
    batch["lidar_aug_matrix"][0, :3, 3] = torch.tensor([0.5, -0.3, 0.2])
    before = batch["points"][0].clone()
    model.eval()
    model.train()
    with torch.no_grad():
        model(**batch, gt_masks_bev=empty_masks())
    shift = (batch["points"][0] - before)[:, :3].mean(0).tolist()
    print("[as released] augmentation translation (0.5, -0.3, 0.2): points moved in place by "
          f"({', '.join(f'{x:.2f}' for x in shift)}) before the LiDAR encoder reads them")


def main():
    """Print the findings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work
    cfg = load_config()
    print(f"[as released] dataset_root {cfg.dataset_root!r}, val ann_file {cfg.data.val.ann_file!r}")
    attempt("config unchanged", cfg)
    public = WEIGHTS / "camera-only-seg.pth"
    attempt("public camera-only-seg.pth as student_ckpt_path",
            set_checkpoints(load_config(), work / "teacher_random.pth", public))
    attempt("public bevfusion-seg.pth as teacher_ckpt_path (does not fit, see below)",
            set_checkpoints(load_config(), WEIGHTS / "bevfusion-seg.pth", work / "student.pth"))
    model = build_model(set_checkpoints(load_config(), work / "teacher_random.pth", work / "student.pth").model)
    compare_teacher(model)
    frozen_teacher(model)
    points_shift(model)


if __name__ == "__main__":
    main()
