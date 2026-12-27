# Few-shot defects

A small experiment: how small can a model get and still find damage from a few photos of intact objects?

![Three damaged objects and the highlighted spots](results/examples.jpg)

Top: photos of damaged objects. Bottom: the spot found after seeing 6 intact ones. Selected examples from [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0), cropped and resized.

## How it works

A 4.4 MB network describes each photo as a grid of 32 x 32 patches. Every patch of a new photo is compared with the closest patch from 5 to 10 photos of intact objects. Patches without a close match are highlighted. No photos of damaged objects are needed.

The method comes from [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529). The network is a shortened EVA-02 Tiny, trained to reproduce the features of the much larger DINOv2.

## Results

Hit rate is the share of damaged photos where the most unusual spot lies on the damage or directly next to it, with 10 intact photos.

| Photos | ROC-AUC | Hit rate |
|---|---:|---:|
| Snacks, one object per photo | 0.956 | 91% |
| Circuit boards | 0.873 | 67% |
| Several small objects per photo | 0.789 | 61% |

- **Size:** DINOv2 (87.8 MB) reaches 0.967 and 90% on the snacks, without the two matching changes below.
- **Matching:** Rotating the intact photos and ignoring the background raises the hit rate by about 4 percentage points. On circuit boards it lowers ROC-AUC by 0.02.
- **Training:** The trained network is not measurably better than the same network without this training.

Intervals, all models and the tests on cookies are in [docs/results.md](docs/results.md).

## Limits

- Objects have to look alike and lie on a plain background.
- Small or low-contrast damage can be missed.
- The most unusual spot is marked in every photo, also in intact ones. There is no verdict on whether an object is damaged.
- Not tested with phone photos.

## Run it

Download [VisA](https://github.com/amazon-science/spot-diff) to `data/visa` first.

```bash
uv sync
uv run pytest
uv run python src/matching_variants.py --data data/visa --split test \
  --models student=models/student.onnx --out data/test.json
```

The results of the final version are in the row `student/rotate+mask`. The commands for training are in [docs/results.md](docs/results.md).
