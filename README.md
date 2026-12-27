# multa-edge

A small experiment: how small can a model get and still find damage from a few photos of intact objects?

Few-shot defect highlighting in the browser. A small network turns each photo into 32 x 32 patch features. Every patch of a new photo is compared with the closest patch from 5 to 10 photos of intact objects, and patches without a close match are highlighted. Photos stay on the device and nothing is trained in the browser.

The method is the one from [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529). This repository makes it small enough to run in a phone browser.

## Benchmark

Four VisA categories (cashew, chewinggum, fryum, pipe_fryum) that were used neither for training nor for choosing the checkpoint, with 10 intact photos and simulated hand-held changes. Hit rate is the share of damaged photos where the most unusual patch lies on the damage or directly next to it. Brackets are 95% bootstrap intervals over photos. The setup differs from the usual VisA protocol, so the numbers cannot be compared with published ones. All rows except the demo use plain matching.

| Model | ROC-AUC | Hit rate | Size |
|---|---:|---:|---:|
| Chance | 0.500 | 6.7% | |
| MobileNetV3-Small | 0.862 [0.829, 0.891] | 70.3% [65.0, 75.4] | 3.7 MB |
| EVA-02 Tiny, first 3 blocks (8-bit) | 0.904 [0.878, 0.927] | 83.9% [79.7, 87.8] | 2.9 MB |
| EVA-02 Tiny, first 6 blocks (8-bit) | 0.935 [0.915, 0.954] | 87.5% [84.0, 91.1] | 4.3 MB |
| EVA-02 Tiny, first 9 blocks (8-bit) | 0.911 [0.885, 0.935] | 82.5% [78.1, 86.4] | 5.8 MB |
| First student, 9 blocks (8-bit) | 0.931 [0.910, 0.952] | 85.4% [81.3, 89.2] | 5.8 MB |
| Current student, 6 blocks (8-bit) | 0.946 [0.926, 0.964] | 86.9% [83.2, 90.4] | 4.4 MB |
| **Demo: current student, rotated references, background mask** | 0.956 [0.940, 0.971] | 91.0% [87.6, 93.9] | 4.4 MB |
| DINOv2 ViT-S/14, teacher | 0.967 [0.953, 0.979] | 90.3% [87.1, 93.3] | 87.8 MB |

### Training brought no measurable gain

The student is the first 6 blocks of EVA-02 Tiny, trained to reproduce DINOv2 features (`distill-v2`, recipe C, seed 42). The rules were written down before the training ([docs/specs/distill-v2.md](docs/specs/distill-v2.md)). On the holdout categories (`pcb1` to `pcb4`), the three seeds are on average slightly better than the same 6 blocks without training, but the difference is within the uncertainty: ROC-AUC +0.005 [-0.009, 0.020] on the training machine and +0.002 [-0.013, 0.017] when measured again on a Mac, where seed 42 is just below the untrained blocks. The recipes in the code differ from the written ones in several points, listed in [results/distill_v2/report.md](results/distill_v2/report.md).

The first student (9 blocks, 5.8 MB) was in the demo before. It is clearly weaker on circuit boards, although intact photos of them were part of its training data.

| 8-bit, plain matching | Snacks | Validation | Circuit boards |
|---|---:|---:|---:|
| First student, 9 blocks | 0.931 / 85.4% | 0.744 / 47.2% | 0.792 / 36.4% |
| EVA-02 Tiny, 6 blocks, no training | 0.935 / 87.5% | 0.761 / 54.7% | 0.897 / 59.9% |
| Current student, 6 blocks | 0.946 / 86.9% | 0.770 / 57.0% | 0.896 / 62.6% |

ROC-AUC / hit rate. Validation: macaroni1, macaroni2, capsules, candle. These photos show several small objects at once and are harder for every model.

### Better matching helps

Two changes to the comparison need no training ([docs/specs/matching.md](docs/specs/matching.md)): the intact photos are also stored rotated by 90, 180 and 270 degrees, and patches that look like the photo border are ignored as background. The combination was chosen on the validation categories. Differences to plain matching with the same student:

| | ROC-AUC | Hit rate |
|---|---:|---:|
| Validation (used for the choice) | 0.789, +0.019 [0.002, 0.036] | 61.5%, +4.5 [1.7, 7.4] |
| Snacks | 0.956, +0.011 [0.002, 0.020] | 91.0%, +4.0 [2.1, 6.3] |
| Circuit boards | 0.873, -0.023 [-0.038, -0.008] | 66.5%, +3.9 [1.3, 6.7] |

On circuit boards the damage is found more often, but intact and damaged boards are harder to tell apart. A likely reason is that parts of a board have a fixed orientation, so rotated references can hide damage. Averaging distances over neighboring patches made the results worse and is not used.

### Model size

![Hit rate by model size for small, medium and large defects](results/size_sweep.png)

Hit rate on all eight categories, with defects split into thirds by area within each category. When DINOv2 is cut from 12 to 2 blocks, the hit rate falls from 76% to 31% for small defects and from 82% to 54% for large ones. Size alone does not decide the result: the first 3 blocks of EVA-02 Tiny (2.9 MB) reach about the hit rate of 8 DINOv2 blocks (16.3 MB), with a lower ROC-AUC. The curves are measured in full precision, the student in 8 bit. The student in the chart is the first one.

### Cookies

On 30 randomly drawn photos of damaged cookies from the [Industry Biscuit (Cookie)](https://www.kaggle.com/datasets/imonbilk/industry-biscuit-cookie-dataset) dataset, the circle was on the damage in 26 photos and unclear in 4. The previous version reached 23, with 3 unclear and 4 misses. The pictures were judged by eye, without knowing which version had produced them. The difference is too small to prove an improvement. ROC-AUC over 1,215 photos is 0.971, compared with 0.961 for the previous version. These are cropped industrial photos. A test with own phone photos is still open.

All numbers are in `results/`, the spec is in [docs/specs/defect-demo.md](docs/specs/defect-demo.md). Results of the 8-bit models vary slightly between machines.

## Web demo

```bash
cd web
npm install
npm run dev
npm test
```

For deployment (e.g. Vercel), set the root directory to `web`, build command to `npm run build`, and output directory to `dist`.

## Evaluate and export

Download [VisA](https://github.com/amazon-science/spot-diff) to `data/visa` first.

```bash
uv sync
uv run pytest
uv run python src/fewshot_eval.py --data data/visa --model teacher
uv run python src/fewshot_eval.py --data data/visa --onnx web/public/model/student.onnx
uv run python src/size_sweep.py --data data/visa
uv run python src/plot_size_sweep.py
uv run python src/export_patch_onnx.py --teacher --out data/teacher_int8.onnx
uv run python src/export_match.py --out web/public/model/match.onnx
uv run python src/matching_variants.py --data data/visa --split validation \
  --models new=web/public/model/student.onnx --out results/matching_validation.json
```

The first student was trained with `src/distill_patch.py`. The script that builds its image list (`data/cache/distill_train_manifest.json`) and the arguments of the final run are not in the repository, so the training cannot be repeated exactly. The data sources are listed in `results/defect_distill_summary.json`.

To train the current student (`distill-v2`):

```bash
uv run python src/build_train_manifest.py --data-root data --out results/distill_v2/train_manifest.json
uv run python src/export_check_v2.py --data data/visa --out results/distill_v2/export_check.json
uv run python src/distill_v2.py --recipe C --seed 42
uv run python src/distill_v2.py --recipe C --seed 43
uv run python src/distill_v2.py --recipe C --seed 44
uv run python src/plot_distill_v2.py
uv run python src/eval_distill_v2.py \
  --baseline data/distill_v2/export_check/eva02_6_default.onnx \
  --seeds data/distill_v2/recipe_C_seed42/best_int8.onnx \
          data/distill_v2/recipe_C_seed43/best_int8.onnx \
          data/distill_v2/recipe_C_seed44/best_int8.onnx \
  --out results/distill_v2/final_eval.json
```

## Earlier experiment: grading refurbished appliances

Predicts `quality_label == "Excellent"` for 2,160 refurbished household appliances from [TudoBonus](https://huggingface.co/datasets/TudoBonus/tudobonus) (CC BY 4.0). A teacher combining DINOv2 patch-attention and TabICLv2 is distilled into a 4 MB student. Evaluated with 5-fold GroupKFold by SKU, so test product models are unseen during training. Only intake metadata is used; post-inspection notes are dropped.

| Model | ROC-AUC | PR-AUC | Brier | Size |
|---|---:|---:|---:|---|
| DINOv2 CLS-only | 0.7275 | 0.4724 | 0.1769 | GPU |
| Student (labels only) | 0.7480 | 0.4921 | 0.1694 | 4.05 MB |
| DINOv2 patch-attention | 0.7598 | 0.5015 | 0.1687 | GPU |
| TabICLv2 (table only) | 0.7650 | 0.5087 | 0.1584 | GPU |
| Student distilled (ONNX) | 0.7665 | 0.5063 | 0.1588 | 4.05 MB |
| Teacher (DINOv2 + TabICLv2) | 0.7770 | 0.5204 | 0.1563 | GPU |

```bash
uv run python src/data.py
uv run python src/teacher.py
uv run python src/distill.py
uv run python src/export_onnx.py
```

The export is written to `results/grading/`.
