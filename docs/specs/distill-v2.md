# Pre-registration: distill-v2

Date: 2026-12-26

## Question

Does training EVA-02 Tiny (first 6 blocks) with DINOv2 ViT-S/14 as teacher beat the same 6 blocks without training, when both are exported to 8-bit ONNX with the same export settings? A clear "no" is a valid result.

## Data split

- Holdout: VisA `pcb1`, `pcb2`, `pcb3`, `pcb4`. Removed from training completely, including intact photos. Not evaluated until Step 5, opened once.
- Validation (selection only): VisA `macaroni1`, `macaroni2`, `capsules`, `candle`. Used to choose export settings, recipe, and checkpoint.
- Test (secondary only): VisA `cashew`, `chewinggum`, `fryum`, `pipe_fryum`. Reported at the end as secondary numbers, never used for decisions.
- Training: 20,100 images with no VisA images, built by `src/build_train_manifest.py` and recorded in `results/distill_v2/train_manifest.json` (`manifest_sha256: a690a8d29a74...`):
  - COCO `val2017` filtered to CC BY 2.0, CC BY-SA 2.0, and public domain (no NC/ND): 1,279 images.
  - Caltech-101 (CC BY 4.0): 9,144 images.
  - TudoBonus (CC BY 4.0): 9,677 images.
- Duplicate check against all 10,821 VisA images: 0 exact SHA-256 duplicates. Near-duplicate screening with 64-bit dHash (Hamming <= 4) flagged only uniform dark-background `candle` photos colliding with one dark COCO photo; no image overlap exists.

## Step 1 baseline reproduction (val, 8-bit ONNX)

- EVA-02 Tiny 6 blocks untrained (`4.32 MB`): val ROC-AUC `0.7603`, hit rate `54.3%` (reference `0.7609 / 54.7%`).
- Current 9-block distilled student (`5.84 MB`): val ROC-AUC `0.7439`, hit rate `45.5%` (reference `0.7441 / 47.2%` on Apple Silicon, `0.7439 / 45.5%` on x86).

## Step 3 export check (without training)

Evaluate 8-bit ONNX export options on the untrained 6-block baseline on val only:
1. Default `quantize_dynamic(QUInt8)` (current baseline).
2. Per-channel weights (`per_channel=True`).
3. Excluding sensitive layers (patch embedding and final norm/projection / attention output projections).
4. Per-channel + excluding sensitive layers.

Constraint: output ONNX <= 6 MB and runs in `onnxruntime-web` with the `wasm` backend. The best export setting on val is frozen and used identically for the baseline and every trained model.

## Step 4 recipes (val only, 1 seed = 42, 4 epochs x 400 steps, batch size 16)

All recipes train 6-block EVA-02 Tiny and evaluate the 8-bit ONNX export at step 0 and after every epoch on val:

- **A (Control):** Old `distill_patch.py` recipe on 6 blocks without `pcb1-4` (`lr=1.5e-3`, `cos + 0.5*rel + 0.5*intra`, 384-dim linear projection).
- **B (Low backbone LR + anchor loss):** Pretrained blocks at `lr=5e-5`, projection at `lr=1e-3`, plus an anchor loss `0.5 * (1 - cos(h_student, h_orig_eva02))` on the 192-dim pre-projection features. Hypothesis: the old high LR overwrote local texture detail in the pretrained blocks.
- **C (Cross-image patch neighborhood ranking):** Recipe B plus a cross-image neighborhood KL loss (`weight=0.5`, `T=0.07`) aligning each patch's similarity distribution over patches from other images in the batch with DINOv2's distribution. Hypothesis: this directly trains the cross-image nearest-neighbor ranking used by PatchCore at inference.
- **D (Small multi-object crops):** Best of A to C with 50% small-object / 2x2 mosaic crops (objects occupying 15% to 40% of the frame) and 50% standard crops. Hypothesis: val photos (`macaroni1`, `macaroni2`, `capsules`, `candle`) contain many small objects per frame.
- **E (192-dim identity head + pure relational/neighborhood distillation):** Keep `proj = nn.Identity()` (192-dim output, 4.32 MB, identical to the untrained 6-block baseline at step 0 with no randomly initialized projection head) and train with `lr=3e-5` using cross-image neighborhood KL + relational geometry + intra-image contrast + anchor loss. Hypothesis: avoiding the random `192 -> 384` projection prevents initial feature destruction and directly improves PatchCore geometry from step 0.

## Selection rule

Highest mean of val ROC-AUC and val hit rate (`0.5 * val_auc + 0.5 * val_hit_rate`), measured on the 8-bit ONNX export.

## Step 5 final measurement and success rule

Train the selected recipe with 3 seeds (`42, 43, 44`). Freeze code, checkpoints, and exports, commit, then evaluate on the holdout (`pcb1-4`) once. Compare with the untrained 6-block baseline on the same photos using a paired bootstrap resampling both photos and seeds.

Success requires all four conditions:
1. Holdout mean paired ROC-AUC gain has a 95% confidence interval strictly above 0.
2. Holdout hit rate is not lower than the untrained 6-block baseline by more than 2 percentage points.
3. All 3 seeds beat the untrained 6-block baseline in holdout ROC-AUC.
4. 8-bit ONNX file is at most 6 MB.

Otherwise the outcome is "no measurable gain" and no extra runs are added.

## Compute and budget note

- 2026-12-26: `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` were not configured. Per user instruction, all runs execute locally on the NVIDIA Tesla T4 GPU on this machine (cost $0.00, within the $15 budget).
