---
venue: ICRA
year: 2026
repo: kxxbeomjun__BridgeTA
url: https://github.com/kxxbeomjun/BridgeTA
commit: "6844687"
paper: "BridgeTA: Bridging the Representation Gap in Knowledge Distillation via Teacher Assistant for Bird's Eye View Map Segmentation"
languages: Python, C++, CUDA
ros: none
upstream_docker: "docker/Dockerfile (same as BEVFusion's) not built as it is: it installs Miniconda, whose channels ask to accept terms; its pip pins were used and need numpy<1.24"
replication_files: CLAUDE.md, docker/osrr/Dockerfile.demo, docker/osrr/fetch_weights.sh, docker/osrr/run_demo.sh, docker/osrr/bridgeta_common.py, docker/osrr/make_inputs.py, docker/osrr/reference_student.py, docker/osrr/as_released.py, docker/osrr/checks.py
base_image: nvidia/cuda:11.3.1-devel-ubuntu20.04
gpu_required: "yes"
data: "downloaded: nuScenes v1.0-mini (public link of the devkit tutorial, 4.2 GB, cameras and LiDAR kept) and BEVFusion's public weights (0.5 GB); no map expansion, so no IoU"
demo: "builds BridgeTA from the released config, runs the camera-only student with BEVFusion's public weights on 27 nuScenes mini frames against the original BEVFusion code, and checks cost, dual-path loss and the FLD/DLD/LLD terms against the paper; no training"
run_command: "docker build -f docker/osrr/Dockerfile.demo -t osrr/kxxbeomjun__bridgeta:demo . && bash docker/osrr/fetch_weights.sh <weights> && docker run --rm --gpus all --shm-size 2g -v <weights>:/weights:ro -v <nuscenes-mini>:/nuscenes:ro osrr/kxxbeomjun__bridgeta:demo"
result: partial
result_detail: "mIoU 60.8 not testable (BridgeTA's weights not released, no training here); as released mmdet3d.models cannot be imported (heads/__init__.py imports a missing heads/bbox), after removing that line the model builds; student output identical to BEVFusion camera-only on 28 inputs with 0 teacher/TA calls; dual-path loss and all 8 distillation terms match the paper's equations; demo RESULT: FAIL on cost only: student 50.1 M parameters (paper 31.8 M, which is what the repo's thop counter shows because it skips 17.3 M) and 155.2 G at batch 1 (paper 456.6 G)"
fixes: "removed the import of the missing heads/bbox in the image; numpy pinned to 1.23.5 (numba 0.48 fails with 1.24); thop added; Ubuntu's Python 3.8 and pip wheels in place of Miniconda; weights from BEVFusion's Dropbox links because the bevfusion.mit.edu links return a web page; checkpoint keys renamed to encoders_student etc.; random stand-in teacher; dataset_root given a trailing slash"
image_size: 12.1 GB
build_minutes: 25
work_minutes: 135
date: "2026-12-25"
---

## Summary

BridgeTA distils a LiDAR-camera teacher into a camera-only student for BEV map segmentation, through a teacher assistant
(TA) and a dual-path loss. The authors released the code on 25 December 2026, on request.

**The accuracy (60.8 mIoU) was not reproduced and cannot be from the release:** BridgeTA's weights are not published, and
we do not train. What could be tested:

- **As released, the code does not import.** `mmdet3d/models/heads/__init__.py` imports `heads/bbox`, which is not in the
  repository. Without that line, the model builds.
- **The method is implemented as in the paper.** `dual_path_loss` agrees with Eqs. 5-8, and the FLD, DLD and LLD terms
  agree with values recomputed from the captured features. Two details of LLD differ from the text (see Result).
- **The student adds nothing at inference.** No teacher or TA module runs, and with BEVFusion's public weights the output
  is identical to that of the original BEVFusion camera-only code.
- **The cost in Table III was not reproduced.** The student has 50.1 M parameters, not 31.8 M. The repository's own counter
  does give 31.84 M, because it skips the Swin feed-forward layers. FLOPs are 155.2 G, not 456.6 G.

The criterion was written before the first run and kept, so the demo prints `RESULT: FAIL` (5 of 6 checks pass).

## Repository

- HEAD `6844687` of `main` (25 December 2026; checked again before the work: not moved). One branch, no release, no weights.
- The code is BEVFusion at about commit `3d91980` (December 2022). `mmdet3d/ops` is identical; the new parts are
  `fusion_models/BridgeTA.py`, `configs/nuscenes/seg/BridgeTA.yaml`, two `bev_fpd.py` files, and small changes in the
  view transforms and the segmentation head. The detection heads and the other configs were removed.
- `BridgeTA.py:139` `dual_path_loss`; `:159` `init_weights_distill`; `:363` `forward_single` with all loss terms.

## Steps

1. **Criterion** (`CRITERION.txt`, before anything was built): C1 import, config and model; C2 student within 0.1 M of
   31.8 M and 1 % of 456.6 G, with the repository's `flops_counter.py` at batch 1; C3 no teacher call and the same output
   as BEVFusion; C4 loss against Eqs. 5-8; C5 the eight distillation terms and the gradients; C6 public weights in the
   student and finite maps on mini frames. The FLOPs counter was changed from mmcv's to the repository's own before any run.
2. **Weights.** `tools/download_pretrained.sh` stops at `mkdir pretrained`, because the folder is in the repository. Its
   `bevfusion.mit.edu` links answer 200 with an HTML page, so `wget` would save web pages as `.pth`. BEVFusion's README now
   has Dropbox links, which work without a login (camera-only-seg 201 MB, bevfusion-seg 173 MB, Swin 110 MB).
3. **Data.** nuScenes v1.0-mini comes from the public link used by the devkit tutorial, no account. It has no
   `maps/expansion/*.json`, so there is no ground truth for the six classes and no IoU was computed.
4. **Image.** `docker/Dockerfile` was not built as it is: Miniconda's channels ask to accept terms of service. The same
   versions were installed with Ubuntu's Python 3.8 and pip wheels. Two things then failed:
   ```
   import numba          -> AttributeError: module 'numpy' has no attribute 'long'      (numpy 1.24.4, not pinned)
   import mmdet3d.models -> ModuleNotFoundError: No module named 'mmdet3d.models.heads.bbox'
   ```
   numpy 1.23.5 fixes the first. For the second, the line `from .bbox import *` is removed in the image. After that,
   154 of 156 modules import; the others are `flops_counter.py` (needs `thop`, not in the Dockerfile) and a duplicate
   file inherited from BEVFusion.
5. **Reference.** At `3d91980` BEVFusion's own camera-only model fails with `forward() takes 11 positional arguments but 12
   were given`, because it passes `metas` by position to `LSSTransform`. The reference script drops that argument, which LSS
   does not use. BridgeTA avoids the problem for the student by passing it by name.
6. **Runs.** A first full run stopped in the reference script (step 5), and a second one in our reading of the map table
   (`KeyError` in our script; C2 had already failed). After these fixes, two complete runs. Much of the time was spent
   waiting for the shared GPU.

## Result

Run 1 (`demo_run1.log`, some lines left out):

```
[C1] ok   BridgeTA built from configs/nuscenes/seg/BridgeTA.yaml
[C6] ok   camera-only-seg.pth in the student: 357 tensors, 0 missing, 0 unexpected, 0 mis-shaped, 0 not loaded
[C2] parameters (M): encoders_student 30.33, decoder_student 18.60, heads_student 1.18, encoders 34.38, fuser 0.12, decoder 18.60, heads 1.18, heads_ta 1.18
[C2] FAIL student 50.12 M, paper 31.8 M
[C2] ok   counted module = BridgeTA test path, max diff 0.0e+00
[C2] mmcv counter (reported only): 210.9 G
[C2] FAIL repo's flops_counter 155.2 G, paper 456.6 G
[C2] reported only: the repo's flops_counter sees 31.84 M parameters; it skips 17.27 M in the Swin feed-forward layers (mmcv Linear) and the fixed 1.00 M grid
[C2] reported only: a batch of 3 (paper: batch 6 on 2 GPUs) gives 465.7 G; the paper's text says 465.6 G where Table III says 456.6 G
[C3] ok   teacher/TA module calls in test mode: 0
[C3] ok   1 synthetic frame(s): max |BridgeTA - BEVFusion| = 0.0e+00
[C3] ok   27 mini frame(s): max |BridgeTA - BEVFusion| = 0.0e+00
[C6] ok   finite 6x200x200 maps on 27 nuScenes mini frames
[C6] sanity only, not the paper's metric: IoU of drivable-or-walkway with the raster map prior of mini 0.753; same prediction turned by 90 degrees 0.215
[C4] ok   1000 random triples: max relative difference to Eqs. 5-8 8.5e-07
[C4] ok   upper bound violated in 0 cases (direct/bound 0.000 to 1.000)
[C4] ok   parallel residuals, eps*=1.0: bound/direct 1.000000
[C4] ok   grid minimum of f(eps) 0.5638, eps* 0.5638
[C4] ok   gradient = gradient with eps* held constant, difference 4.5e-10
[info] latency 93.7 ms median of 30 (paper 61.6 ms, other hardware); peak memory of the whole model 2.28 GiB
[C5] input mini_000, random target masks, random teacher (STAND-INS: only the arithmetic is tested)
[C5] calls: fuse 2, dec 2, cam_s 1, dec_s 1, head_t 2, head_ta 2, head_s 1
[C5] ok   terms returned: 14, expected 14
[C5] ok   loss/fld_ta2s: model 2.13793, recomputed 2.13793
[C5] ok   loss/dld_ta2s: model 1.00094, recomputed 1.00094
[C5] ok   loss/lld_base_ta2s: model 0.30899, recomputed 0.30899
[C5] ok   loss/lld_aux_ta2s: model 0.0757741, recomputed 0.0757741
[C5] parameters with a gradient: encoders_student 198, decoder_student 54, heads_student 8, encoders 0, fuser 0, decoder 0, heads 0, heads_ta 0
[C5] ok   gradients reach the student only
[demo] C1 PASS, C2 FAIL, C3 PASS, C4 PASS, C5 PASS, C6 PASS
[demo] mIoU 60.8 not tested: BridgeTA's weights are not released
[demo] RESULT: FAIL
```

Run 2 (`demo_run2.log`) gives the same verdicts and the same numbers, except for latency (89.5 ms) and a few loss values that differ in the
fourth digit or later, in the model and in the recomputation alike. Another GPU job started during run 2.

| Quantity | Paper | Here |
| --- | --- | --- |
| mIoU, nuScenes val (Tables I, II) | 60.8 | not testable: no weights, no training |
| Student parameters (Table III) | 31.8 M | **50.12 M** (49.12 M trainable); 31.84 M with the repository's counter |
| Student FLOPs (Table III) | 456.6 G | **155.2 G** with the repository's counter, 214.4 G with our own hooks, 210.9 G with mmcv |
| Extra cost of teacher and TA at inference | +0.0 | 0 modules called; output identical to BEVFusion |
| Latency (indicative) | 61.6 ms, probably RTX A6000 | 93.7 and 89.5 ms, RTX 3090 on a busy host, no fp16 |
| Lambdas | not given | 2.0, 1.0, 1.0 in the config |

**Parameters.** `thop` looks layers up by exact type. mmcv wraps `Linear` in its own class, so the 17.27 M parameters (and
about 59 G) of the Swin feed-forward layers are not counted. The other 1.0 M is the fixed frustum grid.

**FLOPs.** Three times the batch-1 value is 465.7 G. The paper's text says 465.6 G ("14% fewer than 541.0", which fits 465.6
and not 456.6), while Table III says 456.6 G. Were the FLOPs counted with a batch of 3 (batch size 6 on 2 GPUs), and were two
digits swapped in the table? Not confirmed.

**Loss.** On 1000 random triples the code agrees with a separate NumPy version to 8.5e-7. The bound
‖R_S − R_T‖² ≤ (1+ε)‖R_S − R_TA‖² + (1+1/ε)‖R_TA − R_T‖² always holds, with equality when the two residuals are parallel, and ε* is
the minimum of f(ε). ε* carries no gradient. The code averages over the channels too, while Eq. 8 divides by H × W only: this is
a constant factor per level, which the lambdas absorb.

**Wiring.** FLD uses (F_fus of teacher, F_fus of TA, F_cam of the student), DLD the decoded features and LLD the predictions, as in
Figs. 2-4. The TA is the teacher's fuser, decoder and head with the teacher's LiDAR and the student's camera features.
Gradients reach the student only. Two details differ from the text, or are not in it:
- LLD base compares sigmoid probabilities, while the paper says logits (`BridgeTA.py:500`).
- LLD aux applies a softmax over the six classes (`:491`), although the head is trained with one sigmoid per class. The
  paper does not say how the KL is computed. The focal loss uses γ = 1.5 (BEVFusion: 2), also not in the paper.

### Findings for the authors

Checked by running, unless marked "read".

1. `mmdet3d/models/heads/__init__.py:1` imports the missing `bbox` package: `tools/train.py` and `tools/test.py` stop there.
2. `configs/nuscenes/default.yaml`: `dataset_root: /data/nuscenes` has no final slash, and file names are appended to it, so
   the dataset stops with `No such file or directory: '/data/nuscenesnuscenes_infos_val.pkl'`. With the slash it gets as far as
   the map expansion, which we do not have. BEVFusion has `data/nuscenes/`; the README also says `data/nuscenes`.
3. The student checkpoint must have the prefixes `encoders_student.`, `decoder_student.` and `heads_student.`. A BEVFusion
   checkpoint has `encoders.` and so on, and stops with `AssertionError: encoders_student. is not in the pretrained model`. The README
   does not mention this. After renaming, `camera-only-seg.pth` fits completely (357 tensors).
4. The teacher of the config is not BEVFusion's public fusion model (depth-aware view transform, 40-channel LiDAR output, 80-channel
   fuser, ResNet decoder). With `bevfusion-seg.pth` the model is built all the same: the mismatch is only printed, and the whole decoder
   keeps random weights. No config to train this teacher is in the repository, and the BEVFusion model class was removed.
5. The teacher does not stay frozen. `init_weights_distill` calls `.eval()`, but mmcv's runner calls `model.train()` in every epoch, and
   `BridgeTA` does not override `train()`. Then all 112 BatchNorm statistics of teacher and TA change without any optimizer
   step, and drop path is active in the teacher. Was this so in the experiments of the paper?
6. In training, the depth-aware view transform subtracts the augmentation translation from the points in place (`vtransforms/base.py`),
   and the teacher's LiDAR encoder reads the shifted points afterwards. This is inherited from BEVFusion.
7. The model always reads both checkpoints and the Swin weights, so `tools/test.py` needs them too, even though they are overwritten.
8. `docker/Dockerfile` does not pin numpy and does not install `thop`; `tools/download_pretrained.sh` fails (step 2).
9. Read: the config has 8 samples per GPU, while the README and the paper say batch size 6.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/kxxbeomjun__BridgeTA.git
cd kxxbeomjun__BridgeTA
docker build -f docker/osrr/Dockerfile.demo -t osrr/kxxbeomjun__bridgeta:demo .
bash docker/osrr/fetch_weights.sh <weights>

# nuScenes v1.0-mini, subject to the nuScenes terms of use
curl -L -C - -o <data>/v1.0-mini.tgz https://www.nuscenes.org/data/v1.0-mini.tgz
mkdir -p <nuscenes-mini> && tar xzf <data>/v1.0-mini.tgz -C <nuscenes-mini>

docker run --rm --gpus all --shm-size 2g --cpus=2 --memory=24g \
    -v <weights>:/weights:ro -v <nuscenes-mini>:/nuscenes:ro osrr/kxxbeomjun__bridgeta:demo
```

The demo takes about 5 minutes; it was tested on a 24 GB RTX 3090 only. It ends with `RESULT: FAIL` because of C2.

## Limitations / notes

- No training and no optimizer step. Computing a loss and its gradient on fixed tensors is a check only.
- STAND-INS: the teacher has random weights and the targets of the loss check are random masks. They test the
  arithmetic and the wiring, not the quality of the distillation.
- The student ran with BEVFusion's public baseline weights, not with BridgeTA's.
- On 27 of the 81 mini_val frames, the predicted drivable area and walkway overlap the raster road map of nuScenes mini with
  IoU 0.753 (0.215 with the prediction turned by 90 degrees). This only shows that the pipeline is aligned. It is not the paper's metric.
- There is no CPU path: `bev_pool` is CUDA only. Built and run with 2 CPUs and 24 GB; other jobs used the host's CPUs.
- nuScenes data and weights are not in the image and are not redistributed.

## Reviewer note (main session, 2026-12-25)

Checked against the source, the raw logs and the paper; the result stays **partial**.

- Own count from BEVFusion's public `camera-only-seg.pth` (without buffers): 50.115 M parameters, of which 17.274 M in the Swin
  feed-forward layers and 0.997 M in the fixed frustum grid. The rest is 31.84 M, the paper's 31.8 M. So the paper's number is
  explained by the counter, and is the same for the baseline: the comparison between methods in Table III is not affected by it.
- In the image, mmcv's `Linear` is not `torch.nn.Linear`, and mmcv's epoch runner calls `self.model.train()`; `BridgeTA` has no `train()` of its own.
- The paper's text has 465.6 G and Table III 456.6 G, as quoted. The batch-of-3 explanation is a guess.
- The missing `heads/bbox`, the missing slash in `dataset_root`, `mkdir pretrained` on an existing folder, the checkpoint prefixes
  and the sigmoid before the LLD base loss were read in the source at `6844687`.
- The criterion file is older than the first build and was not changed after the FAIL.
