# Few-shot defects

A small experiment: how small can a model get and still find damage from a few photos of intact objects?

![Three damaged objects and the highlighted spots](results/examples.jpg)

The top row shows damaged objects, the bottom row what the model marks after seeing 6 intact ones. These are selected examples from [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0), cropped and resized.

## How it works

A 4.4 MB network turns each photo into a grid of 32 x 32 patches. For a new photo, every patch is compared with the closest patch from 5 to 10 photos of intact objects, and patches without a close match are highlighted. It never sees a damaged object beforehand.

The method comes from [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529). The network consists of the first 6 blocks of EVA-02 Tiny and was trained to copy the features of DINOv2, which is about 20 times larger.

## Results

Measured on VisA with 10 intact photos per object. The hit rate is the share of damaged photos where the most unusual patch lies on the damage or directly next to it.

| Photos | ROC-AUC | Hit rate |
|---|---:|---:|
| Snacks, one object per photo | 0.956 | 91% |
| Circuit boards | 0.873 | 67% |
| Several small objects per photo | 0.789 | 61% |

DINOv2 itself reaches 0.967 and 90% on the snacks, but with plain matching. Here the intact photos are also stored in three rotated versions and the background is ignored, which raises the hit rate by about 4 percentage points. On circuit boards this costs 0.02 ROC-AUC.

The training did not help measurably. The same network without it gives about the same results.

All models, the intervals and a test on cookies are in [docs/results.md](docs/results.md).

## Limits

It works best with one object on a plain background, and the objects have to look alike. Small or low-contrast damage is often missed. The most unusual patch is marked in every photo, including intact ones, so the result does not say whether an object is damaged. Phone photos have not been tested.

## Run it

Download [VisA](https://github.com/amazon-science/spot-diff) to `data/visa` first.

```bash
uv sync
uv run pytest
uv run python src/matching_variants.py --data data/visa --split test \
  --models student=models/student.onnx --out data/test.json
```

The results of the final version are in the row `student/rotate+mask`. The commands for training are in [docs/results.md](docs/results.md).
