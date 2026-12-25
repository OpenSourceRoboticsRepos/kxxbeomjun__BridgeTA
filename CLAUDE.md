# CLAUDE.md

Notes for working in this repository (BridgeTA, ICRA 2026, arXiv 2508.09599).

## What it is

Knowledge distillation for BEV map segmentation on nuScenes, built on BEVFusion (mit-han-lab/bevfusion, commit
3d91980 or close to it). A frozen LiDAR-camera teacher and a teacher assistant (TA: the teacher's fuser, decoder and
head fed with the teacher's LiDAR features and the student's camera features) train a camera-only student. At test
time only the student runs. The authors' weights are not released.

## Layout

- `mmdet3d/models/fusion_models/BridgeTA.py`: the model, `dual_path_loss`, checkpoint loading, FLD/DLD/LLD terms
- `configs/nuscenes/seg/BridgeTA.yaml`: teacher, student, lambdas; it inherits `seg/default.yaml`,
  `nuscenes/default.yaml` and `configs/default.yaml`
- `mmdet3d/ops`: CUDA operators, built by `python setup.py develop` (`FORCE_CUDA=1` without a visible GPU)
- `tools/`: train, test, data conversion and download scripts from BEVFusion
- `docker/Dockerfile`: upstream image, not changed by us

## Docker (replication files in `docker/osrr/`)

- `Dockerfile.demo`: CUDA 11.3, Python 3.8, PyTorch 1.10.1, mmcv-full 1.4.0, mmdet 2.20.0
- `fetch_weights.sh`: BEVFusion's public weights (0.5 GB)
- `run_demo.sh`: runs `make_inputs.py`, `reference_student.py` (original BEVFusion), `as_released.py`, `checks.py`

```bash
docker build -f docker/osrr/Dockerfile.demo -t bridgeta:demo .
bash docker/osrr/fetch_weights.sh <weights>
docker run --rm --gpus all --shm-size 2g -v <weights>:/weights:ro -v <nuscenes-mini>:/nuscenes:ro bridgeta:demo
```

The demo needs a GPU (`bev_pool` has no CPU version) and never trains: it makes no optimizer step. The teacher in the
demo is a random stand-in, because no public checkpoint has the architecture of the config.
