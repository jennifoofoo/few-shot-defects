# distill-v2 Report

**Question:** Does training EVA-02 Tiny (first 6 blocks) with DINOv2 ViT-S/14 as teacher beat the same 6 blocks without training, both exported to 8-bit ONNX with the same export settings?

**Verdict: no measurable gain** under the pre-registered holdout rule (`web/` left unchanged).

## Protocol and data

- Pre-registered in `docs/specs/distill-v2.md` before any new training.
- Training data (`results/distill_v2/train_manifest.json`, `manifest_sha256: a690a8d29a74...`): 20,100 images with zero VisA images (COCO `val2017` CC BY / CC BY-SA / public domain: 1,279; Caltech-101 CC BY 4.0: 9,144; TudoBonus CC BY 4.0: 9,677). Exact SHA-256 duplicates against all 10,821 VisA images: 0.
- Split: holdout `pcb1-4` (opened once after freezing code and exports), validation `macaroni1`, `macaroni2`, `capsules`, `candle` (selection only), test `cashew`, `chewinggum`, `fryum`, `pipe_fryum` (secondary only). The Industry Biscuit cookie dataset was not present on this machine.
- Compute: local NVIDIA Tesla T4 GPU.

## Export check (Step 3, untrained 6-block baseline on val only)

| Export variant | Size | Val ROC-AUC | Val Hit | Mean (0.5 AUC + 0.5 Hit) |
|---|---:|---:|---:|---:|
| `default` (QUInt8, per-tensor) | 4.32 MB | 0.7603 | 54.3% | **0.6515** (selected) |
| `per_channel` | 4.39 MB | 0.7618 | 53.6% | 0.6488 |
| `exclude_sensitive` | 4.77 MB | 0.7553 | 53.7% | 0.6462 |
| `per_channel_exclude_sensitive` | 4.83 MB | 0.7611 | 54.2% | 0.6513 |

Verified that `eva02_6_default.onnx` loads and runs in `onnxruntime-web` with the `wasm` backend (`[1, 1024, 192]`).

## Recipe selection (Step 4, 8-bit ONNX on val, seed 42)

| Recipe | Best epoch | Size | Val ROC-AUC | Val Hit | Selection mean |
|---|---:|---:|---:|---:|---:|
| Untrained 6-block baseline | - | 4.32 MB | 0.7603 | 54.3% | 0.6515 |
| A: old recipe (6 blocks, no PCB) | 4 (trained) | 4.40 MB | 0.7226 | 36.8% | 0.5452 |
| B: low backbone LR (5e-5) + EVA anchor | 4 | 4.40 MB | 0.7580 | 52.7% | 0.6425 |
| **C: B + cross-image 1-NN ranking loss** | **2** | **4.40 MB** | **0.7697** | **57.3%** | **0.6712 (selected)** |
| D: C + small-object crop augmentation | 4 | 4.40 MB | 0.7675 | 54.0% | 0.6535 |
| E: 192-dim identity head + rel/rank/anchor | 1 (trained) | 4.32 MB | 0.7468 | 55.0% | 0.6485 |

Curves from step 0 through epoch 4 are in `results/distill_v2/val_curves.png`.

## Final 3-seed evaluation (Step 5, holdout opened once)

| Model | Size | Holdout (`pcb1-4`) AUC / Hit | Val AUC / Hit | Test AUC / Hit |
|---|---:|---:|---:|---:|
| Untrained 6-block baseline (8-bit) | 4.32 MB | 0.8941 / 59.2% | 0.7603 / 54.3% | 0.9314 / 86.4% |
| Recipe C seed 42 (8-bit) | 4.40 MB | 0.8980 / 63.1% | 0.7697 / 57.3% | 0.9445 / 86.7% |
| Recipe C seed 43 (8-bit) | 4.40 MB | 0.8986 / 61.7% | 0.7938 / 57.0% | 0.9453 / 87.1% |
| Recipe C seed 44 (8-bit) | 4.40 MB | 0.9018 / 63.1% | 0.7688 / 55.0% | 0.9416 / 87.2% |
| Old 9-block student (8-bit) | 5.84 MB | 0.7902 / 36.1% | 0.7439 / 45.5% | 0.9316 / 85.1% |
| DINOv2 ViT-S/14 teacher (FP32) | 87.8 MB | 0.8637 / 53.2% | 0.8140 / 69.0% | 0.9668 / 90.3% |

**Paired multi-seed bootstrap vs untrained 6-block baseline (resampling photos and seeds):**
- **Holdout (`pcb1-4`, primary):** ROC-AUC `+0.0054 [-0.0087, +0.0202]`, hit rate `+3.43 pp [-0.88, +7.59]`.
- **Validation:** ROC-AUC `+0.0172 [-0.0068, +0.0420]`, hit rate `+2.14 pp [-1.50, +5.88]`.
- **Test (secondary):** ROC-AUC `+0.0124 [+0.0004, +0.0248]`, hit rate `+0.60 pp [-1.81, +3.06]`.

**Success check:** 3/3 seeds beat baseline on holdout ROC-AUC (pass), hit rate within 2 pp (pass, +3.43 pp), size <= 6 MB (pass, 4.40 MB), **holdout ROC-AUC 95% CI strictly above 0 (fail, lower bound -0.0087)**.

**Why:** On `pcb1-4`, the DINOv2 teacher itself (0.8637 / 53.2%) trails the untrained 6-block EVA-02 Tiny baseline (0.8941 / 59.2%), leaving little teacher signal to improve holdout ROC-AUC. On the secondary test split where DINOv2 is stronger (0.9668), Recipe C achieves a small positive paired gain (+0.0124 [0.0004, 0.0248]) while shrinking the model from 5.84 MB to 4.40 MB.

## Added 2026-12-27: deviations and second measurement

The training code differs from the recipes in `docs/specs/distill-v2.md`:

| Recipe | Written | In `src/distill_v2.py` |
|---|---|---|
| A | learning rate 1.5e-3 | 3e-4, so A is not the old recipe |
| B, C, D | projection learning rate 1e-3 | 3e-4 |
| C, D, E | neighborhood loss with T = 0.07 | T = 0.1, plus a loss on the closest similarity |
| D | 2 x 2 mosaics, objects at 15% to 40% of the frame | no mosaics, one photo shrunk to 40% to 75% side length |

All recipes used the same rules for selection and success, so the verdict stays the same. The comparison with recipe A says nothing about the old training.

The exported files were measured again on Apple Silicon. The baseline there is a separate export of the same 6 blocks. Paired difference on `pcb1-4`, all three seeds: ROC-AUC +0.0017 [-0.0131, 0.0165], hit rate +1.9 pp [-2.3, 5.8]. On the test categories the ROC-AUC gain is +0.0094 [-0.0023, 0.0216], so the small gain reported above is not confirmed.

Seed 42 is now used in the demo because it replaces a weaker model, not because training helped.
