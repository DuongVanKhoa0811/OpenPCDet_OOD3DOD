# CenterPoint on 15 known Argoverse 2 classes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a CenterPoint detector on the 15 "known" Argoverse 2 classes to reproduce HD-OOD3D's stage-1 baseline (~35.2 mAP) and produce a checkpoint to freeze for the later OOD stage.

**Architecture:** Add one OpenPCDet config (`centerpoint_15known.yaml`) adapting the nuScenes `cbgs_voxel01_res3d_centerpoint` template to AV2 (15-class heads, `[-72,72]` xy range, no velocity head), plus a small tested change to `Argo2Dataset.evaluation()` so mAP is averaged over the 15 known classes. Then validate on a bounded subset (smoke), run the full 2-GPU 10-epoch training, and evaluate.

**Tech Stack:** OpenPCDet v0.6.0, PyTorch 2.11 + CUDA 12.8, spconv-cu120, `av2==0.2.0`, 2× RTX 6000 Ada (48 GB).

**Spec:** `docs/superpowers/specs/2026-07-05-centerpoint-argo2-15class-design.md`

## Global Constraints

- Conda env: **`OpenPCDet`** (`conda activate OpenPCDet`, Python 3.10). Activate before every command below.
- `numpy` must stay **<2** (currently 1.26.4) — do not upgrade.
- Runnable scripts are invoked **from within `tools/`** (they use `_init_path.py`). Dataset `DATA_PATH` is `../data/argo2` relative to `tools/`.
- No CUDA-extension rebuild is needed — all changes are Python/YAML (editable install).
- **`.gitignore` excludes `*.yaml` and `*.sh`** → new config files must be staged with **`git add -f`**. Python and Markdown files stage normally.
- A harmless `/bin/bash: .../libtinfo.so.6: no version information available` line prefixes shell output on this machine — ignore it.
- Class-name convention: config/info use `Regular_vehicle`; AV2 eval categories are upper snake `REGULAR_VEHICLE`.
- The 15 known classes (verbatim, order used in `CLASS_NAMES`):
  `Regular_vehicle, Pedestrian, Bollard, Construction_cone, Stop_sign, Sign, Bus, Truck, Bicycle, Bicyclist, Wheeled_device, Box_truck, Large_vehicle, Construction_barrel, Vehicular_trailer`

---

## File Structure

- **Create** `tools/cfgs/argo2_models/centerpoint_15known.yaml` — the detector+data+optimizer config (the whole experiment definition).
- **Modify** `pcdet/datasets/argo2/argo2_dataset.py` — add `known_eval_categories()` helper and call it in `evaluation()` (restrict averaged mAP to known classes).
- **Create** `tests/argo2/test_eval_categories.py` — fast unit tests for the helper.
- **Create** `docs/superpowers/results/2026-07-05-centerpoint-argo2-15class-results.md` — final metrics vs. the paper (Task 5 deliverable).
- Throwaway (git-ignored, under `data/` and the scratchpad) — subset info pkls and helper scripts used only for the smoke test.

Ordering rationale: config (Task 1) and eval patch (Task 2) are independent code changes, each reviewable alone. The bounded smoke test (Task 3) exercises both on real data before the ~12–20 h full run (Task 4). Evaluation (Task 5) consumes Task 2's patch and the Task 4 checkpoint.

---

### Task 1: Add the CenterPoint 15-known config

**Files:**
- Create: `tools/cfgs/argo2_models/centerpoint_15known.yaml`
- Verify with: throwaway `…/scratchpad/dryrun_centerpoint15.py` (build + one forward/backward)

**Interfaces:**
- Consumes: existing `cfgs/dataset_configs/argo2_dataset.yaml` (via `_BASE_CONFIG_`); OpenPCDet modules `CenterPoint`, `MeanVFE`, `VoxelResBackBone8x`, `HeightCompression`, `BaseBEVBackbone`, `CenterHead`.
- Produces: config at `cfgs/argo2_models/centerpoint_15known.yaml` → `cfg.TAG = centerpoint_15known`, `cfg.EXP_GROUP_PATH = argo2_models`; outputs land in `output/argo2_models/centerpoint_15known/<extra_tag>/`.

- [ ] **Step 1: Write the config file**

Create `tools/cfgs/argo2_models/centerpoint_15known.yaml` with exactly:

```yaml
CLASS_NAMES: ['Regular_vehicle', 'Pedestrian', 'Bollard', 'Construction_cone', 'Stop_sign',
              'Sign', 'Bus', 'Truck', 'Bicycle', 'Bicyclist', 'Wheeled_device',
              'Box_truck', 'Large_vehicle', 'Construction_barrel', 'Vehicular_trailer']

DATA_CONFIG:
    _BASE_CONFIG_: cfgs/dataset_configs/argo2_dataset.yaml

    POINT_CLOUD_RANGE: [-72.0, -72.0, -3.0, 72.0, 72.0, 5.0]

    DATA_PROCESSOR:
        - NAME: mask_points_and_boxes_outside_range
          REMOVE_OUTSIDE_BOXES: True

        - NAME: shuffle_points
          SHUFFLE_ENABLED: {
            'train': True,
            'test': True
          }

        - NAME: transform_points_to_voxels
          VOXEL_SIZE: [0.1, 0.1, 0.2]
          MAX_POINTS_PER_VOXEL: 20
          MAX_NUMBER_OF_VOXELS: {
            'train': 120000,
            'test': 160000
          }

MODEL:
    NAME: CenterPoint

    VFE:
        NAME: MeanVFE

    BACKBONE_3D:
        NAME: VoxelResBackBone8x

    MAP_TO_BEV:
        NAME: HeightCompression
        NUM_BEV_FEATURES: 256

    BACKBONE_2D:
        NAME: BaseBEVBackbone
        LAYER_NUMS: [5, 5]
        LAYER_STRIDES: [1, 2]
        NUM_FILTERS: [128, 256]
        UPSAMPLE_STRIDES: [1, 2]
        NUM_UPSAMPLE_FILTERS: [256, 256]

    DENSE_HEAD:
        NAME: CenterHead
        CLASS_AGNOSTIC: False

        CLASS_NAMES_EACH_HEAD: [
            ['Regular_vehicle'],
            ['Large_vehicle', 'Bus', 'Box_truck', 'Truck', 'Vehicular_trailer'],
            ['Pedestrian', 'Bicyclist'],
            ['Bicycle', 'Wheeled_device'],
            ['Bollard', 'Construction_cone', 'Construction_barrel'],
            ['Sign', 'Stop_sign'],
        ]

        SHARED_CONV_CHANNEL: 64
        USE_BIAS_BEFORE_NORM: True
        NUM_HM_CONV: 2
        SEPARATE_HEAD_CFG:
            HEAD_ORDER: ['center', 'center_z', 'dim', 'rot']
            HEAD_DICT: {
                'center': {'out_channels': 2, 'num_conv': 2},
                'center_z': {'out_channels': 1, 'num_conv': 2},
                'dim': {'out_channels': 3, 'num_conv': 2},
                'rot': {'out_channels': 2, 'num_conv': 2},
            }

        TARGET_ASSIGNER_CONFIG:
            FEATURE_MAP_STRIDE: 8
            NUM_MAX_OBJS: 500
            GAUSSIAN_OVERLAP: 0.1
            MIN_RADIUS: 2

        LOSS_CONFIG:
            LOSS_WEIGHTS: {
                'cls_weight': 1.0,
                'loc_weight': 0.25,
                'code_weights': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]
            }

        POST_PROCESSING:
            SCORE_THRESH: 0.1
            POST_CENTER_LIMIT_RANGE: [-74.0, -74.0, -5.0, 74.0, 74.0, 7.0]
            MAX_OBJ_PER_SAMPLE: 500
            NMS_CONFIG:
                NMS_TYPE: nms_gpu
                NMS_THRESH: 0.2
                NMS_PRE_MAXSIZE: 1000
                NMS_POST_MAXSIZE: 83

    POST_PROCESSING:
        RECALL_THRESH_LIST: [0.3, 0.5, 0.7]
        EVAL_METRIC: kitti

OPTIMIZATION:
    BATCH_SIZE_PER_GPU: 6
    NUM_EPOCHS: 10

    OPTIMIZER: adam_onecycle
    LR: 0.001
    WEIGHT_DECAY: 0.01
    MOMENTUM: 0.9

    MOMS: [0.95, 0.85]
    PCT_START: 0.4
    DIV_FACTOR: 10
    DECAY_STEP_LIST: [35, 45]
    LR_DECAY: 0.1
    LR_CLIP: 0.0000001

    LR_WARMUP: False
    WARMUP_EPOCH: 1

    GRAD_NORM_CLIP: 10
```

- [ ] **Step 2: Write the dry-run verification script**

Create `<scratchpad>/dryrun_centerpoint15.py` (replace `<scratchpad>` with the session scratchpad dir):

```python
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

# Run with CWD=tools/ so the relative _BASE_CONFIG_ and DATA_PATH resolve.
cfg_from_yaml_file('cfgs/argo2_models/centerpoint_15known.yaml', cfg)
logger = common_utils.create_logger()

train_set, train_loader, _ = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=2,
    dist=False, workers=2, logger=logger, training=True, total_epochs=1, seed=0,
)
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
model.cuda().train()

batch = next(iter(train_loader))
load_data_to_gpu(batch)
ret_dict, tb_dict, disp_dict = model(batch)
loss = ret_dict['loss'].mean()
loss.backward()

assert torch.isfinite(loss), 'loss is not finite'
print('DRYRUN OK: loss=%.4f | num_classes=%d | grid_size=%s' % (
    loss.item(), len(cfg.CLASS_NAMES), str(train_set.grid_size)))
```

- [ ] **Step 3: Run the dry-run to verify config parses, dataset+model build, and one train step works**

Run (from repo root):

```bash
conda activate OpenPCDet
cd tools && python <scratchpad>/dryrun_centerpoint15.py
```

Expected: after dataset/model construction logs, a final line like
`DRYRUN OK: loss=<finite number, e.g. 20-90> | num_classes=15 | grid_size=[1440 1440   40]`
and exit code 0. `grid_size` **must** be `[1440 1440 40]` (confirms `[-72,72]` xy at 0.1 and 8 m z at 0.2). No NaN, no shape/assert errors.

If it fails on OOM during the single forward, it will not (batch 2) — any failure here is a config error to fix before proceeding.

- [ ] **Step 4: Commit the config**

```bash
cd /home/khoadv/projects/OOD_OD_3D/OpenPCDet_OOD3DOD
git add -f tools/cfgs/argo2_models/centerpoint_15known.yaml
git commit -m "feat(argo2): CenterPoint config for 15 known classes (HD-OOD3D stage 1)"
```

---

### Task 2: Restrict evaluation mAP to the known classes

**Files:**
- Modify: `pcdet/datasets/argo2/argo2_dataset.py` (add helper near module top after imports, ~line 18; call it in `evaluation()` at the `categories = ...` block, currently lines 465-466)
- Create: `tests/argo2/test_eval_categories.py`

**Interfaces:**
- Produces: `known_eval_categories(competition_categories, gt_categories, class_names) -> set[str]` — the upper-cased AV2 category names that are simultaneously valid competition categories, present in the GT, and among the model's known classes. `evaluation()` uses its result as the `categories` set that drives `DetectionCfg(categories=...)` and `valid_categories`.

- [ ] **Step 1: Write the failing tests**

Create `tests/argo2/test_eval_categories.py`:

```python
from pcdet.datasets.argo2.argo2_dataset import known_eval_categories


def test_restricts_to_known_upper_and_present():
    competition = ['REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD', 'DOG', 'MOTORCYCLE']
    gt_present = ['REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD', 'DOG', 'MOTORCYCLE']
    class_names = ['Regular_vehicle', 'Pedestrian', 'Bollard']  # Dog/Motorcycle are unknown
    assert known_eval_categories(competition, gt_present, class_names) == {
        'REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD'}


def test_excludes_known_class_absent_from_gt():
    competition = ['REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD']
    gt_present = ['REGULAR_VEHICLE', 'PEDESTRIAN']  # no Bollard GT in this run
    class_names = ['Regular_vehicle', 'Pedestrian', 'Bollard']
    assert known_eval_categories(competition, gt_present, class_names) == {
        'REGULAR_VEHICLE', 'PEDESTRIAN'}


def test_excludes_category_not_in_competition_set():
    competition = ['REGULAR_VEHICLE']  # only valid competition category
    gt_present = ['REGULAR_VEHICLE', 'PEDESTRIAN']
    class_names = ['Regular_vehicle', 'Pedestrian']
    assert known_eval_categories(competition, gt_present, class_names) == {'REGULAR_VEHICLE'}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run (from repo root):

```bash
conda activate OpenPCDet
python -c "import pytest" 2>/dev/null || pip install pytest   # dev-only dependency
python -m pytest tests/argo2/test_eval_categories.py -v
```

Expected: collection succeeds but tests FAIL with `ImportError: cannot import name 'known_eval_categories'` (the helper does not exist yet).

- [ ] **Step 3: Add the helper function**

In `pcdet/datasets/argo2/argo2_dataset.py`, add this module-level function immediately after the imports block (after line 16, `from .argo2_utils.constants import LABEL_ATTR`):

```python
def known_eval_categories(competition_categories, gt_categories, class_names):
    """Categories to average detection AP over.

    The intersection of (a) the official AV2 competition categories, (b) the
    categories actually present in the ground-truth feather, and (c) the model's
    known classes (upper-cased to match AV2's ``REGULAR_VEHICLE`` naming). This
    keeps ``AVERAGE_METRICS`` a mean over the known classes only, matching the
    HD-OOD3D closed-set protocol.
    """
    known = {name.upper() for name in class_names}
    return set(competition_categories) & set(gt_categories) & known
```

- [ ] **Step 4: Call the helper in `evaluation()`**

In `pcdet/datasets/argo2/argo2_dataset.py`, inside `evaluation()`, replace these two lines (currently ~465-466):

```python
        categories = set(x.value for x in CompetitionCategories)
        categories &= set(gts["category"].unique().tolist())
```

with:

```python
        categories = known_eval_categories(
            [x.value for x in CompetitionCategories],
            gts["category"].unique().tolist(),
            class_names,
        )
```

The downstream `DetectionCfg(categories=tuple(sorted(categories)), ...)` and
`valid_categories = sorted(categories) + ["AVERAGE_METRICS"]` are unchanged (both accept a set).

- [ ] **Step 5: Run the tests to verify they pass**

Run:

```bash
python -m pytest tests/argo2/test_eval_categories.py -v
```

Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add pcdet/datasets/argo2/argo2_dataset.py tests/argo2/test_eval_categories.py
git commit -m "feat(argo2): average eval mAP over known classes only + tests"
```

---

### Task 3: Bounded end-to-end smoke test on a data subset

Validates the config **and** the eval patch on real data in a few minutes before committing ~12–20 h of compute. Not a code change — a go/no-go gate. Uses tiny subset info pkls so 1 epoch + eval finish fast and a checkpoint is actually written.

**Files:**
- Create (throwaway, git-ignored): `data/argo2/argo2_infos_train_smoke.pkl`, `data/argo2/argo2_infos_val_smoke.pkl`, `<scratchpad>/make_smoke_subset.py`

**Interfaces:**
- Consumes: Task 1 config, Task 2 patched `evaluation()`, prepared `data/argo2/`.
- Produces: a smoke checkpoint under `output/argo2_models/centerpoint_15known/smoke/ckpt/` and a printed 15-class eval table.

- [ ] **Step 1: Write the subset-builder script**

Create `<scratchpad>/make_smoke_subset.py`:

```python
import pickle, os
root = 'data/argo2'  # run from repo root
for split, n in [('train', 400), ('val', 200)]:
    src = os.path.join(root, f'argo2_infos_{split}.pkl')
    with open(src, 'rb') as f:
        infos = pickle.load(f)
    subset = infos[:n]
    dst = os.path.join(root, f'argo2_infos_{split}_smoke.pkl')
    with open(dst, 'wb') as f:
        pickle.dump(subset, f)
    print(f'{split}: wrote {len(subset)} infos -> {dst}')
```

- [ ] **Step 2: Build the subsets**

Run (from repo root):

```bash
conda activate OpenPCDet
python <scratchpad>/make_smoke_subset.py
```

Expected:
```
train: wrote 400 infos -> data/argo2/argo2_infos_train_smoke.pkl
val: wrote 200 infos -> data/argo2/argo2_infos_val_smoke.pkl
```

- [ ] **Step 3: Smoke-train 1 epoch on the 400-frame subset (single GPU)**

Run (from repo root):

```bash
cd tools && CUDA_VISIBLE_DEVICES=0 python train.py \
  --cfg_file cfgs/argo2_models/centerpoint_15known.yaml \
  --batch_size 2 --epochs 1 --workers 4 --extra_tag smoke \
  --set DATA_CONFIG.INFO_PATH.train "['argo2_infos_train_smoke.pkl']" \
        DATA_CONFIG.INFO_PATH.test "['argo2_infos_val_smoke.pkl']"
```

Expected: ~200 iterations, finishing in a few minutes. The progress bar shows a **finite, generally decreasing** `loss` (no `nan`/`inf`). At the end a checkpoint is saved to
`output/argo2_models/centerpoint_15known/smoke/ckpt/checkpoint_epoch_1.pth`.
Confirm it exists:

```bash
ls ../output/argo2_models/centerpoint_15known/smoke/ckpt/
```

- [ ] **Step 4: Smoke-evaluate to exercise the patched eval path end-to-end**

Run (from `tools/`):

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --cfg_file cfgs/argo2_models/centerpoint_15known.yaml \
  --batch_size 4 --workers 4 --extra_tag smoke \
  --ckpt ../output/argo2_models/centerpoint_15known/smoke/ckpt/checkpoint_epoch_1.pth \
  --set DATA_CONFIG.INFO_PATH.test "['argo2_infos_val_smoke.pkl']"
```

Expected: the AV2 evaluator runs and a metrics table is logged whose **row index is exactly the 15 known categories plus `AVERAGE_METRICS`** — i.e. NONE of the 11 unknown categories (`DOG`, `MOTORCYCLE`, `SCHOOL_BUS`, …) appear. AP values will be ~0 (model trained for 1 epoch on 400 frames) — that is fine; this step verifies the **eval path and the known-class restriction**, not accuracy. If the 11 unknowns appear in the table, Task 2 is wrong — fix before proceeding.

- [ ] **Step 5: Record the go/no-go (no commit)**

This is a validation gate; there is nothing to commit (artifacts are git-ignored). Proceed to Task 4 only if: dry-run/training produced finite decreasing loss, a checkpoint was written, and the eval table showed exactly the 15 known categories + `AVERAGE_METRICS`.

---

### Task 4: Full 10-epoch training on both GPUs

**Files:** none created/modified. Produces the git-ignored checkpoint at
`output/argo2_models/centerpoint_15known/default/ckpt/checkpoint_epoch_10.pth`.

**Interfaces:**
- Consumes: Task 1 config (full `INFO_PATH`, not the smoke subset).
- Produces: `checkpoint_epoch_10.pth` — the frozen-detector input for the OOD stage and the artifact Task 5 evaluates.

- [ ] **Step 1: Launch distributed training in a detached session**

Run inside `tmux` (this runs ~12–20 h) from the repo root:

```bash
conda activate OpenPCDet
cd tools && sh scripts/dist_train.sh 2 \
  --cfg_file cfgs/argo2_models/centerpoint_15known.yaml \
  --workers 8
```

This uses `BATCH_SIZE_PER_GPU: 6` from the config → 12 total across the two GPUs. Do **not** pass `--extra_tag`, so outputs go to `.../centerpoint_15known/default/`.

- [ ] **Step 2: Confirm it started cleanly**

In another shell:

```bash
tail -f output/argo2_models/centerpoint_15known/default/log_train_*.txt
```

Expected: config dump, then per-iteration `epoch: 0/10 ... loss: <finite>` lines with the loss trending down. If it dies with **CUDA out of memory**, lower the per-GPU batch: re-launch adding `--set OPTIMIZATION.BATCH_SIZE_PER_GPU 4` (8 total).

- [ ] **Step 3: Wait for completion and confirm the final checkpoint**

When training finishes (10 epochs), verify:

```bash
ls -lh output/argo2_models/centerpoint_15known/default/ckpt/checkpoint_epoch_10.pth
```

Expected: the file exists (hundreds of MB). This is the deliverable checkpoint. No commit (git-ignored).

---

### Task 5: Evaluate the final model and record results vs. paper

**Files:**
- Create: `docs/superpowers/results/2026-07-05-centerpoint-argo2-15class-results.md`

**Interfaces:**
- Consumes: `checkpoint_epoch_10.pth` (Task 4), patched `evaluation()` (Task 2).
- Produces: recorded 15-class mAP + per-class AP table, compared to the paper's 35.2.

- [ ] **Step 1: Evaluate on the full validation set (both GPUs)**

Run from the repo root:

```bash
conda activate OpenPCDet
cd tools && sh scripts/dist_test.sh 2 \
  --cfg_file cfgs/argo2_models/centerpoint_15known.yaml \
  --workers 8 \
  --ckpt ../output/argo2_models/centerpoint_15known/default/ckpt/checkpoint_epoch_10.pth
```

Expected: the AV2 evaluator prints a metrics table indexed by the 15 known categories + `AVERAGE_METRICS`. The `AVERAGE_METRICS` **`AP`** value is the 15-class mAP; it should be ≈ **0.352** (target within ~±0.02). The evaluation runs on all 23,547 val frames (no `--set` subset override here). Note the printed table and the log path
`output/argo2_models/centerpoint_15known/default/eval/…/log_eval_*.txt`.

- [ ] **Step 2: Record the results**

Create `docs/superpowers/results/2026-07-05-centerpoint-argo2-15class-results.md` filling in the actual numbers from Step 1 (replace every `<…>`):

```markdown
# Results: CenterPoint on 15 known Argoverse 2 classes

**Date:** <YYYY-MM-DD of the eval run>
**Checkpoint:** output/argo2_models/centerpoint_15known/default/ckpt/checkpoint_epoch_10.pth
**Config:** tools/cfgs/argo2_models/centerpoint_15known.yaml
**Eval:** full AV2 val split (23,547 frames), mAP averaged over the 15 known classes.

## Headline

| Metric | This run | Paper (§III-B.3) |
|---|---|---|
| 15-class mAP | <AVERAGE_METRICS AP> | 35.2 |

## Per-class AP

| Class | AP |
|---|---|
<one row per known class from the printed table>

## Notes

- Training: 10 epochs, adam_onecycle lr 1e-3, wd 0.01, batch <total used>, 2× RTX 6000 Ada.
- Deviations from paper / assumptions: z-range [-3,5] (paper unspecified); no CBGS; no gt-sampling.
- <any anomalies: rare-class APs, divergence, OOM fallback used, etc.>
```

- [ ] **Step 3: Commit the results**

```bash
git add docs/superpowers/results/2026-07-05-centerpoint-argo2-15class-results.md
git commit -m "docs(argo2): record 15-class CenterPoint eval results vs HD-OOD3D"
```

---

## Post-plan cleanup (optional)

Remove throwaway smoke artifacts once the full run is validated:

```bash
rm -f data/argo2/argo2_infos_train_smoke.pkl data/argo2/argo2_infos_val_smoke.pkl
rm -rf output/argo2_models/centerpoint_15known/smoke
```

## Definition of done

- `centerpoint_15known.yaml` committed; dry-run produced a finite loss with `grid_size=[1440 1440 40]`.
- `evaluation()` averages over the 15 known classes; unit tests pass; smoke eval showed only the 15 known categories.
- Full 10-epoch training completed; `checkpoint_epoch_10.pth` exists.
- 15-class mAP recorded and within ~±2 of the paper's 35.2; results committed.
- Checkpoint is ready to freeze for the stage-2 OOD MLP (separate spec/plan).
