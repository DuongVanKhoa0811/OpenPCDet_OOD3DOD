# Results: CenterPoint on 15 known Argoverse 2 classes

**Date:** 2026-07-05
**Checkpoint:** `output/argo2_models/centerpoint_15known/default/ckpt/checkpoint_epoch_10.pth`
**Config:** `tools/cfgs/argo2_models/centerpoint_15known.yaml`
**Eval:** full AV2 val split (23,547 frames), mAP averaged over the 15 known classes.
Numbers taken from the post-training auto-eval of `epoch_10` in
`output/argo2_models/centerpoint_15known/default/train_20260705-052333.log`
(equivalent to `dist_test.sh 2 --ckpt checkpoint_epoch_10.pth`; deterministic).

## Headline

| Metric | This run | Paper (§III-B.3) |
|---|---|---|
| **15-class mAP (AP)** | **33.4** | **35.2** |

Gap ≈ 1.8 mAP (~95% of the paper), which is expected given the paper leaves
several hyperparameters unstated (see Deviations).

## Per-class metrics (AV2)

| Class | AP | CDS | ATE | ASE | AOE |
|---|---|---|---|---|---|
| Regular_vehicle | 0.585 | 0.493 | 0.358 | 0.165 | 0.415 |
| Construction_barrel | 0.554 | 0.443 | 0.145 | 0.244 | 0.883 |
| Pedestrian | 0.552 | 0.404 | 0.247 | 0.237 | 1.393 |
| Bollard | 0.458 | 0.333 | 0.147 | 0.463 | 0.871 |
| Bicycle | 0.397 | 0.306 | 0.334 | 0.238 | 0.884 |
| Construction_cone | 0.396 | 0.291 | 0.142 | 0.451 | 0.851 |
| Stop_sign | 0.336 | 0.269 | 0.168 | 0.404 | 0.343 |
| Box_truck | 0.327 | 0.275 | 0.479 | 0.194 | 0.144 |
| Bus | 0.319 | 0.262 | 0.518 | 0.171 | 0.335 |
| Bicyclist | 0.298 | 0.231 | 0.221 | 0.252 | 0.994 |
| Vehicular_trailer | 0.205 | 0.153 | 0.715 | 0.188 | 0.692 |
| Truck | 0.202 | 0.175 | 0.433 | 0.141 | 0.127 |
| Wheeled_device | 0.175 | 0.140 | 0.377 | 0.147 | 0.830 |
| Sign | 0.154 | 0.119 | 0.317 | 0.348 | 0.557 |
| Large_vehicle | 0.058 | 0.045 | 0.543 | 0.261 | 0.484 |
| **AVERAGE_METRICS** | **0.334** | **0.263** | 0.343 | 0.260 | 0.653 |

Sanity: common classes rank high, rare/large or thin classes (`Large_vehicle`,
`Sign`, `Wheeled_device`) low — consistent with AV2's class imbalance and no CBGS.

## Training run

- 10 epochs, `adam_onecycle` LR 1e-3, weight decay 0.01, momentum 0.9, focal loss.
- Batch 12 total (`BATCH_SIZE_PER_GPU: 6` × 2), 2× RTX 6000 Ada (48 GB), no OOM.
- Wall-clock ≈ 11.5 h (05:23 → 17:07), distributed via `bash scripts/dist_train.sh 2`.
- Point cloud range `[-72, 72]` xy, voxel `[0.1, 0.1, 0.2]`, grid `1440×1440×40`.

## Deviations from paper / assumptions

- **z-range `[-3, 5]`** (paper gives only the x-y range) — chosen to keep an 8 m
  span → `NUM_BEV_FEATURES = 256`.
- **No CBGS, no GT-sampling** (matches the paper's "classical training regime";
  `Argo2Dataset` implements neither and no `gt_database` was built).
- **Batch 6/GPU** (paper does not state batch size); LR kept at the paper's 1e-3.
- 6-head class grouping (Section 3.2 of the spec) chosen by size/semantics.
- These unstated choices plausibly account for the ~1.8 mAP gap.

## Environment fixes required (torch 2.11 vs stock OpenPCDet)

Four pre-existing code incompatibilities had to be fixed to train+eval on this
machine (all committed; see memory `openpcdet-torch211-eval-gotchas`):
1. `torch.load` needs `weights_only=False` (torch ≥2.6 default).
2. AV2 eval needs an absolute `dataset_dir` (pathlib doubles relative map paths).
3. `dist_*.sh` → `python -m torch.distributed.run`, run with `bash` (not `sh`).
4. argo2 `format_results` must use `boxes_lidar` (not the `(N,4)` `bbox` template)
   so empty-detection frames don't `IndexError`.

## Deliverable

`checkpoint_epoch_10.pth` is ready to freeze as the stage-1 detector for the
HD-OOD3D stage-2 OOD MLP (separate spec/plan).
