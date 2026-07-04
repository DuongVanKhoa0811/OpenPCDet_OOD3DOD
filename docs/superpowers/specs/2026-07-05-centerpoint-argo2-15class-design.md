# Design: CenterPoint on 15 known Argoverse 2 classes (HD-OOD3D stage 1)

**Date:** 2026-07-05
**Status:** Approved (design), pending implementation plan
**Scope:** Closed-set 3D detector only — the first stage of HD-OOD3D. This trains a
CenterPoint detector on the 15 "known" Argoverse 2 classes so that (a) we reproduce the
paper's ~35.2 mAP baseline and (b) we obtain a frozen detector to build the stage-2 OOD
MLP on later. **The OOD MLP / pseudo-labelling stages are out of scope for this task.**

## 1. Background

Replicating *HD-OOD3D: Supervised and Unsupervised Out-of-Distribution object detection in
LiDAR data* (Soum-Fontez et al., IROS 2025), `paper/HD-OOD3D.pdf`. Paper §III-B.3
("Implementation and metrics") describes the base detector:

> We train a CenterPoint object detector on the Argoverse 2 dataset with classical training
> regimes. Our implementation is based on the OpenPCDet framework. Specifically, CenterPoint
> is trained and evaluated in the [−72.0, 72.0] m x-y range and uses a voxel size of
> [0.1, 0.1, 0.2] m. We augment the data using random flipping along the x-axis, rotation
> around the z-axis, and random scaling of the point clouds in the [0.95, 1.05] range. We use
> the Adam optimizer with a OneCycle learning rate, initialized at 1e−3, a weight decay of
> 0.01, momentum of 0.9, and train for ten epochs, using a focal loss to compute the
> gradients. **This model obtained a mAP score of 35.2 on the known classes (15 labels).**

The Argoverse 2 sensor dataset is already prepared under `data/argo2/`
(`argo2_infos_train.pkl` = 110,071 frames, `argo2_infos_val.pkl` = 23,547 frames,
`val_anno.feather`, and `training/velodyne/*.bin`). No `gt_database` was generated, which is
consistent with the paper (no GT-sampling augmentation).

## 2. Class taxonomy

The paper splits AV2's 26 evaluation categories (`av2.evaluation.detection.constants.CompetitionCategories`)
into 15 known (`C`) + 11 unknown (`U`). This is a clean partition. Class names below use this
repo's convention (`REGULAR_VEHICLE` → `Regular_vehicle`, produced by
`argo2_dataset.py` via `c.lower().capitalize()`).

**Known (15) — CenterPoint trains and is evaluated on these:**

```
Regular_vehicle, Pedestrian, Bollard, Construction_cone, Stop_sign, Sign, Bus, Truck,
Bicycle, Bicyclist, Wheeled_device, Box_truck, Large_vehicle, Construction_barrel,
Vehicular_trailer
```

**Unknown (11) — never seen by CenterPoint; reserved for the stage-2 OOD work:**

```
Motorcyclist, Wheeled_rider, Mobile_pedestrian_crossing_sign, Truck_cab, School_bus,
Articulated_bus, Message_board_trailer, Motorcycle, Wheelchair, Stroller, Dog
```

Because `CLASS_NAMES` lists only the 15 known, OpenPCDet's data pipeline drops GT boxes of
all other categories at load time, so the detector trains on the 15 known only. No dataset
regeneration is needed.

## 3. Architecture / component design

### 3.1 New config — `tools/cfgs/argo2_models/centerpoint_15known.yaml`

Adapted from `tools/cfgs/nuscenes_models/cbgs_voxel01_res3d_centerpoint.yaml` (same voxel
size) with three AV2-specific changes: the 15-class `CLASS_NAMES`/heads, the `[-72, 72]` x-y
range, and **removal of the velocity head** (AV2 boxes are 7-DoF `(x,y,z,dx,dy,dz,heading)`
— there is no velocity to regress).

Full intended config:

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

Notes on key values:

- **`code_weights` (8 entries):** regression target order is `center(2), center_z(1),
  dim(3), rot(2)` → indices 0-7; the `0.2, 0.2` down-weights the `rot` (sin/cos) terms,
  mirroring the nuScenes template with the two `vel` entries removed.
- **Augmentation** is inherited unchanged from `argo2_dataset.yaml`
  (`random_world_flip` along x, `random_world_rotation` ±0.785 rad, `random_world_scaling`
  [0.95, 1.05]) — this already matches the paper exactly. No GT-sampling.
- **`NUM_BEV_FEATURES: 256`** holds because the z-span is 8 m → 40 input z-voxels →
  `VoxelResBackBone8x` yields z=2 × 128 channels = 256. Changing the z-span would change this.
- **Focal loss:** the paper's "focal loss to compute the gradients" is satisfied by default —
  `CenterHead` uses a penalty-reduced Gaussian focal loss (`FocalLossCenterNet`) for the
  heatmap classification, so no extra loss config is required.

### 3.2 Evaluation patch — `pcdet/datasets/argo2/argo2_dataset.py`

`Argo2Dataset.evaluation()` currently averages AP over every AV2 category present in the GT
feather (all 26), so `AVERAGE_METRICS` would be a 26-class mean, not the paper's 15-class
mAP. Add one line to restrict the averaged categories to the model's known classes:

```python
categories = set(x.value for x in CompetitionCategories)
categories &= set(gts["category"].unique().tolist())
categories &= set(name.upper() for name in class_names)   # NEW: restrict to the known classes
```

`class_names` is already a parameter of `evaluation()` and is passed the config's
`CLASS_NAMES` by `test.py`. `.upper()` maps `Regular_vehicle` → `REGULAR_VEHICLE` to match
AV2's category strings. This is safe: AV2 detection eval scores each category independently,
so ignoring the 11 unknown GTs does not change any known-class AP; it only removes them from
the average. `valid_categories` (built from `categories`) then contains the 15 known +
`AVERAGE_METRICS`, so eval prints the 15-class mAP directly.

This is the only change to library (`pcdet/`) code, and it is reversible.

## 4. Data flow

```
data/argo2/argo2_infos_train.pkl  ──▶ Argo2Dataset.__getitem__
   (per-frame annos: name/location/dimensions/rotation_y)   │  drops non-known GT (CLASS_NAMES=15)
                                                             ▼
   points training/velodyne/<idx>.bin (N×4: x,y,z,intensity) ──▶ MeanVFE ▶ VoxelResBackBone8x
                                                             ▶ HeightCompression ▶ BaseBEVBackbone
                                                             ▶ CenterHead (6 groups, 15 classes)
train:  focal-loss heatmap + L1 box regression, adam_onecycle, 10 epochs
eval:   predictions ──▶ format_results (name.upper()) ──▶ dts.feather
        GT = val_anno.feather ──▶ evaluation() (categories ∩ known 15) ──▶ AV2 evaluate() ──▶ mAP
```

## 5. Workflow

1. Write `tools/cfgs/argo2_models/centerpoint_15known.yaml`; **`git add -f`** it
   (`.gitignore` excludes `*.yaml`).
2. Apply the one-line `evaluation()` patch.
3. **Smoke test** (validate pipeline before committing ~12–20 h of compute): 1 GPU,
   `--batch_size 2 --epochs 1 --extra_tag smoke`; watch ~100 iters for a healthy, decreasing
   loss and no NaN/shape errors; stop early. Optionally run `test.py` on the resulting partial
   checkpoint to exercise the eval path end-to-end.
4. **Full training:** `sh scripts/dist_train.sh 2 --cfg_file cfgs/argo2_models/centerpoint_15known.yaml`
   → outputs to `output/argo2_models/centerpoint_15known/default/`
   (ckpts in `.../ckpt/`, log + config copy at the run root, TensorBoard under `.../tensorboard/`).
5. **Evaluation:** `sh scripts/dist_test.sh 2 --cfg_file cfgs/argo2_models/centerpoint_15known.yaml --ckpt <last>`;
   read the 15-class `AVERAGE_METRICS` mAP.

## 6. Testing / success criteria

- **Pipeline:** smoke test runs forward+backward+loss without NaN or shape errors, and the
  eval path produces a metrics table.
- **Convergence:** full 10-epoch run completes; loss decreases; no divergence.
- **Primary metric:** 15-class mAP ≈ **35.2** (target within ~±2 absolute).
- **Per-class sanity:** common classes (`Regular_vehicle`, `Pedestrian`) score high; rare
  knowns (e.g. `Wheeled_device`) score low — consistent with AV2's class imbalance.
- **Deliverable:** a trained checkpoint suitable to freeze for the stage-2 OOD MLP.

## 7. Assumptions & decisions

- **z-range `[-3, 5]` m** (8 m span): the paper specifies only the x-y range `[-72, 72]`. The
  8 m span is chosen to (a) cover AV2 ground-to-tall-vehicle extent in the ego frame and
  (b) preserve `NUM_BEV_FEATURES = 256`. One-line change if we later tune it.
- **No CBGS / no GT-sampling:** matches the paper's "classical training regime";
  `Argo2Dataset` has no balanced-resampling implementation and no `gt_database` exists.
  Adding either (to fight AV2 class imbalance) is deferred — only revisit if the baseline
  falls short of 35.2 and we want to exceed it.
- **`BATCH_SIZE_PER_GPU: 6`** (12 total across 2× RTX 6000 Ada, 48 GB): the paper does not
  state batch size; 6/GPU is a starting point to tune after the smoke test. LR stays at the
  paper's `1e-3` regardless.
- **Voxelization knobs** (`MAX_POINTS_PER_VOXEL: 20`, `120k/160k` voxels) adopt the
  AV2-tuned values from the existing `cbgs_voxel01_voxelnext.yaml` rather than the nuScenes
  template's, since AV2 point clouds are denser.

## 8. Out of scope

Stage-2 HD-OOD3D (the frozen-detector + MLP OOD head, the AUROC/FPR-95/AUPR evaluation
protocol of paper §IV, and the unsupervised pseudo-label generation of §V) is a separate
spec/plan cycle built on top of the checkpoint produced here.
