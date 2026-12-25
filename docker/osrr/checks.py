"""Checks of the BridgeTA release that need no training. No optimizer step is made."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from bridgeta_common import (
    NUSCENES, WEIGHTS, empty_masks, load_config, set_checkpoints, synthetic_frame, to_device,
)
from mmcv.cnn import Linear as MmcvLinear
from mmcv.cnn import get_model_complexity_info
from PIL import Image
from pyquaternion import Quaternion
from torch import nn

from mmdet3d.models import build_model
from mmdet3d.models.fusion_models.BridgeTA import BridgeTA
from mmdet3d.models.utils.flops_counter import flops_counter

PAPER_PARAMS, PAPER_FLOPS, PAPER_LATENCY = 31.8, 456.6, 61.6
STUDENT = ("encoders_student", "decoder_student", "heads_student")
TEACHER = ("encoders", "fuser", "decoder", "heads", "heads_ta")


class Student(nn.Module):
    """The modules that BridgeTA runs at test time, with an image-only signature."""

    def __init__(self, model, batch):
        super().__init__()
        self.camera = model.encoders_student["camera"]
        self.decoder = model.decoder_student
        self.head = model.heads_student["map"]
        self.matrices = {k: v for k, v in batch.items() if k not in ("img", "points", "metas")}
        self.points = batch["points"]

    def forward(self, img):
        """Images (1, 6, 3, H, W) to the six map probabilities."""
        if img.dim() == 4:
            img = img[None]
        x = self.camera["neck"](self.camera["backbone"](img[0]))
        x = x if isinstance(x, torch.Tensor) else x[0]
        x, _ = self.camera["vtransform"](x[None], self.points, **self.matrices, metas=None)
        return self.head(self.decoder["neck"](self.decoder["backbone"](x)))[0]


class Report:
    """Collects the verdict of each criterion."""

    def __init__(self):
        self.verdicts = {}

    def add(self, name, passed, text):
        """Print one line; a criterion passes when all its lines pass."""
        self.verdicts[name] = self.verdicts.get(name, True) and bool(passed)
        print(f"[{name}] {'ok  ' if passed else 'FAIL'} {text}", flush=True)


def rel(a, b):
    """Relative difference of two numbers."""
    return abs(a - b) / max(abs(b), 1e-12)


def check_cost(report, model, work):
    """C2: parameters and FLOPs of the student."""
    count = {n: sum(p.numel() for p in getattr(model, n).parameters()) / 1e6 for n in STUDENT + TEACHER}
    params = sum(count[n] for n in STUDENT)
    print("[C2] parameters (M): " + ", ".join(f"{n} {v:.2f}" for n, v in count.items()))
    report.add("C2", abs(params - PAPER_PARAMS) <= 0.1, f"student {params:.2f} M, paper {PAPER_PARAMS} M")
    batch = to_device(synthetic_frame())
    student = Student(model, batch).eval()
    with torch.no_grad():
        direct = model(**batch, gt_masks_bev=empty_masks())[0]["masks_bev"]
        same = (student(batch["img"]).cpu()[0] - direct).abs().max().item()
        report.add("C2", same <= 1e-4, f"counted module = BridgeTA test path, max diff {same:.1e}")
        flops, _ = get_model_complexity_info(
            student, (6, 3, 256, 704), print_per_layer_stat=False, as_strings=False
        )
        print(f"[C2] mmcv counter (reported only): {flops / 1e9:.1f} G")
        macs, counted = flops_counter(student, (batch["img"],))
    report.add("C2", rel(macs / 1e9, PAPER_FLOPS) <= 0.01,
               f"repo's flops_counter {macs / 1e9:.1f} G, paper {PAPER_FLOPS} G")
    # thop looks layers up by their exact type, so it skips mmcv's own Linear class
    skipped = sum(p.numel() for m in student.modules() if type(m) is MmcvLinear for p in m.parameters())
    grid = student.camera["vtransform"].frustum.numel()
    print(f"[C2] reported only: the repo's flops_counter sees {counted / 1e6:.2f} M parameters; it skips "
          f"{skipped / 1e6:.2f} M in the Swin feed-forward layers (mmcv Linear) and the fixed {grid / 1e6:.2f} M grid")
    print(f"[C2] reported only: a batch of 3 (paper: batch 6 on 2 GPUs) gives {3 * macs / 1e9:.1f} G; "
          "the paper's text says 465.6 G where Table III says 456.6 G")
    (work / "cost.json").write_text(json.dumps({"params_M": params, "macs_G": macs / 1e9}))


def check_inference(report, model, work):
    """C3 and C6: only the student runs, and it equals the original BEVFusion."""
    calls = []
    hooks = [
        module.register_forward_hook(lambda *_, n=name: calls.append(n))
        for name in TEACHER for module in getattr(model, name).modules()
    ]
    worst = {"synthetic": 0.0, "mini": 0.0}
    count = {"synthetic": 0, "mini": 0}
    finite, stats = True, []
    for path in sorted((work / "frames").glob("*.pt")):
        batch = torch.load(path)
        with torch.no_grad():
            out = model(**to_device(batch), gt_masks_bev=empty_masks())[0]["masks_bev"]
        kind = path.stem.split("_")[0]
        reference = torch.load(work / "reference" / path.name)
        worst[kind] = max(worst[kind], (out - reference).abs().max().item())
        count[kind] += 1
        finite = finite and bool(torch.isfinite(out).all()) and tuple(out.shape) == (6, 200, 200)
        if kind == "mini":
            stats.append(prior_agreement(out, batch["metas"][0]))
    for hook in hooks:
        hook.remove()
    report.add("C3", not calls, f"teacher/TA module calls in test mode: {len(calls)}")
    for kind, diff in worst.items():
        if count[kind]:
            report.add("C3", diff <= 1e-4, f"{count[kind]} {kind} frame(s): max |BridgeTA - BEVFusion| = {diff:.1e}")
    report.add("C6", count["mini"] > 0 and finite, f"finite 6x200x200 maps on {count['mini']} nuScenes mini frames")
    if stats:
        mean = np.mean(stats, axis=0)
        print("[C6] sanity only, not the paper's metric: IoU of drivable-or-walkway with the raster map prior of "
              f"mini {mean[0]:.3f}; same prediction turned by 90 degrees {mean[1]:.3f}")


def prior_agreement(probabilities, meta):
    """Compare with the 0.1 m road raster of nuScenes mini (road and sidewalk, no classes)."""
    if not hasattr(prior_agreement, "maps"):
        tables = {n: json.loads((NUSCENES / "v1.0-mini" / f"{n}.json").read_text()) for n in ("map", "log")}
        logs = {log["token"]: log["location"] for log in tables["log"]}
        prior_agreement.maps = {
            logs[token]: entry["filename"] for entry in tables["map"] for token in entry["log_tokens"]
            if token in logs
        }
    Image.MAX_IMAGE_PIXELS = None
    raster = np.asarray(Image.open(NUSCENES / prior_agreement.maps[meta["location"]]).convert("L"))
    axis = np.arange(-49.75, 50, 0.5)
    xyz = np.stack(np.meshgrid(axis, axis, indexing="ij") + [np.zeros((200, 200))], -1).reshape(-1, 3)
    for translation, rotation in (meta["lidar2ego"], meta["ego2global"]):
        xyz = xyz @ Quaternion(rotation).rotation_matrix.T + np.asarray(translation)
    column = (xyz[:, 0] * 10).astype(int).clip(0, raster.shape[1] - 1)
    row = (raster.shape[0] - xyz[:, 1] * 10).astype(int).clip(0, raster.shape[0] - 1)
    prior = raster[row, column].reshape(200, 200) > 127
    mask = ((probabilities[0] > 0.5) | (probabilities[2] > 0.5)).numpy()
    return [(m & prior).sum() / max((m | prior).sum(), 1) for m in (mask, np.rot90(mask))]


def reference_dual_path(student, assistant, teacher):
    """Eqs. 5-8 in float64 NumPy, with the mean over all entries as squared norm."""
    a = np.sqrt(np.mean((student - assistant) ** 2))
    b = np.sqrt(np.mean((assistant - teacher) ** 2))
    eps = b / a
    return (1 + 1 / eps) * b**2, (1 + eps) * a**2, eps


def check_loss(report, model):
    """C4: dual_path_loss against the paper's equations."""
    rng = np.random.RandomState(0)
    worst, violations, slack = 0.0, 0, []
    for _ in range(1000):
        scale = 10.0 ** rng.uniform(-2, 1, 3)
        shape = (2, 4, 6, 6)
        arrays = [rng.randn(*shape) * s + rng.randn() for s in scale]
        ours = model.dual_path_loss(*[torch.tensor(x) for x in arrays])
        t2ta, ta2s, _ = reference_dual_path(*arrays)
        worst = max(worst, rel(ours[0].item(), t2ta), rel(ours[1].item(), ta2s))
        direct = np.mean((arrays[0] - arrays[2]) ** 2)
        bound = sum(ours).item()
        violations += direct > bound * (1 + 1e-9)
        slack.append(direct / bound)
    report.add("C4", worst <= 1e-4, f"1000 random triples: max relative difference to Eqs. 5-8 {worst:.1e}")
    report.add("C4", violations == 0, f"upper bound violated in {violations} cases (direct/bound {min(slack):.3f}"
                                      f" to {max(slack):.3f})")
    student, delta = rng.randn(2, 4, 6, 6), rng.randn(2, 4, 6, 6)
    for ratio in (0.1, 1.0, 7.0):
        triple = [torch.tensor(x) for x in (student, student - delta, student - (1 + ratio) * delta)]
        bound = sum(model.dual_path_loss(*triple)).item()
        direct = np.mean(((1 + ratio) * delta) ** 2)
        report.add("C4", rel(bound, direct) <= 1e-3, f"parallel residuals, eps*={ratio}: bound/direct {bound / direct:.6f}")
    arrays = [rng.randn(2, 4, 6, 6) * s for s in (1.0, 0.7, 0.2)]
    _, _, eps = reference_dual_path(*arrays)
    a2, b2 = np.mean((arrays[0] - arrays[1]) ** 2), np.mean((arrays[1] - arrays[2]) ** 2)
    grid = eps * np.linspace(0.2, 5, 4801)
    best = grid[np.argmin((1 + grid) * a2 + (1 + 1 / grid) * b2)]
    report.add("C4", rel(best, eps) <= 2e-3, f"grid minimum of f(eps) {best:.4f}, eps* {eps:.4f}")

    tensors = [torch.tensor(x, requires_grad=True) for x in arrays]
    sum(model.dual_path_loss(*tensors)).backward()
    n = arrays[0].size
    fixed = [
        (1 + eps) * 2 / n * (arrays[0] - arrays[1]),
        (1 + 1 / eps) * 2 / n * (arrays[1] - arrays[2]) - (1 + eps) * 2 / n * (arrays[0] - arrays[1]),
    ]
    diff = max(np.abs(t.grad.numpy() - g).max() / np.abs(g).max() for t, g in zip(tensors, fixed))
    report.add("C4", diff <= 1e-4, f"gradient = gradient with eps* held constant, difference {diff:.1e}")


def focal(logits, target, gamma=1.5):
    """Sigmoid focal loss as in the released head."""
    p = torch.sigmoid(logits)
    pt = torch.where(target > 0, p, 1 - p)
    return (-(1 - pt) ** gamma * torch.log(pt)).mean()


def check_wiring(report, model, work):
    """C5: recompute the distillation terms from captured tensors."""
    frame = sorted((work / "frames").glob("*.pt"))[0]
    batch = to_device(torch.load(frame))
    torch.manual_seed(1)
    target = (torch.rand(1, 6, 200, 200, device="cuda") > 0.5).long()
    print(f"[C5] input {frame.stem}, random target masks, random teacher (STAND-INS: only the arithmetic is tested)")
    seen = {}

    def keep(name, pick=lambda out: out):
        def hook(_module, _inputs, out):
            value = pick(out)
            value = value[0] if isinstance(value, (list, tuple)) else value
            seen.setdefault(name, []).append(value.detach().double().cpu())
        return hook

    hooks = [
        model.encoders_student["camera"]["vtransform"].register_forward_hook(keep("cam_s")),
        model.fuser.register_forward_hook(keep("fuse")),
        model.decoder["neck"].register_forward_hook(keep("dec")),
        model.decoder_student["neck"].register_forward_hook(keep("dec_s")),
        model.heads["map"].register_forward_hook(keep("head_t", lambda out: out[1])),
        model.heads_ta["map"].register_forward_hook(keep("head_ta", lambda out: out[1])),
        model.heads_student["map"].register_forward_hook(keep("head_s", lambda out: out[1])),
    ]
    model.train()
    model.zero_grad()
    losses = model(**batch, gt_masks_bev=target)
    for hook in hooks:
        hook.remove()
    print("[C5] calls: " + ", ".join(f"{k} {len(v)}" for k, v in seen.items()))

    fus_t, fus_ta = seen["fuse"]
    dec_t, dec_ta = seen["dec"]
    (t_t, s_t), (ta_ta, s_ta) = seen["head_t"], seen["head_ta"]
    s_s, cfg = seen["head_s"][0], load_config().model
    want = {}
    levels = {
        "fld": (cfg.lambda_fld, seen["cam_s"][0], fus_ta, fus_t),
        "dld": (cfg.lambda_dld, seen["dec_s"][0], dec_ta, dec_t),
        "lld_base": (cfg.lambda_lld, *[torch.sigmoid(x) for x in (s_s, ta_ta, t_t)]),
    }
    for name, (weight, *triple) in levels.items():
        t2ta, ta2s, eps = reference_dual_path(*[x.numpy() for x in triple])
        want[f"loss/{name}_t2ta"], want[f"loss/{name}_ta2s"] = weight * t2ta, weight * ta2s
        print(f"[C5] {name}: shape {tuple(triple[0].shape)}, lambda {weight}, eps* {eps:.3f}")
    for name, teacher, student in (("t2s", t_t, s_t), ("ta2s", ta_ta, s_ta)):
        p, q = teacher.softmax(1), student.softmax(1)
        want[f"loss/lld_aux_{name}"] = cfg.lambda_lld * (p * (p / q).log()).sum(1).mean().item()
    for index, name in enumerate(cfg.heads_student.map.classes):
        want[f"loss/map/{name}/focal"] = focal(s_s[:, index], target[:, index].cpu()).item()
    report.add("C5", set(want) == set(losses), f"terms returned: {len(losses)}, expected {len(want)}")
    for name, value in want.items():
        if name in losses:
            got = losses[name].item()
            report.add("C5", rel(got, value) <= 1e-3, f"{name}: model {got:.6g}, recomputed {value:.6g}")

    sum(losses.values()).backward()
    with_grad = {n: sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in getattr(model, n).parameters())
                 for n in STUDENT + TEACHER}
    print("[C5] parameters with a gradient: " + ", ".join(f"{n} {v}" for n, v in with_grad.items()))
    report.add("C5", all(with_grad[n] for n in STUDENT) and not any(with_grad[n] for n in TEACHER),
               "gradients reach the student only")
    model.zero_grad()
    model.eval()


def check_latency(model, runs=30):
    """Indicative only: the host is shared and the paper used an RTX A6000."""
    batch = to_device(synthetic_frame())
    times = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for index in range(runs + 5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(**batch, gt_masks_bev=empty_masks())
            torch.cuda.synchronize()
            if index >= 5:
                times.append(1e3 * (time.perf_counter() - start))
    print(f"[info] latency {np.median(times):.1f} ms median of {runs} (paper {PAPER_LATENCY} ms, other hardware); "
          f"peak memory of the whole model {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    """Run C1 to C6 and print the result line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work
    report = Report()
    cfg = set_checkpoints(load_config(), work / "teacher_random.pth", work / "student.pth")
    model = build_model(cfg.model).cuda().eval()
    report.add("C1", isinstance(model, BridgeTA), "BridgeTA built from configs/nuscenes/seg/BridgeTA.yaml")

    source = torch.load(WEIGHTS / "camera-only-seg.pth", map_location="cpu")["state_dict"]
    source = {k.replace(".", "_student.", 1): v for k, v in source.items()}
    own = {k: v for k, v in model.state_dict().items() if k.startswith(tuple(f"{n}." for n in STUDENT))}
    shapes = [k for k in own if k in source and own[k].shape != source[k].shape]
    values = [k for k in own if k in source and k not in shapes and not torch.equal(own[k].cpu(), source[k])]
    missing, extra = set(own) - set(source), set(source) - set(own)
    report.add("C6", not (missing or extra or shapes or values),
               f"camera-only-seg.pth in the student: {len(own)} tensors, {len(missing)} missing, {len(extra)} "
               f"unexpected, {len(shapes)} mis-shaped, {len(values)} not loaded")

    check_cost(report, model, work)
    check_inference(report, model, work)
    check_loss(report, model)
    check_latency(model)
    check_wiring(report, model, work)
    print("[demo] " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in sorted(report.verdicts.items())))
    print("[demo] mIoU 60.8 not tested: BridgeTA's weights are not released")
    print(f"[demo] RESULT: {'PASS' if all(report.verdicts.values()) else 'FAIL'}")


if __name__ == "__main__":
    main()
