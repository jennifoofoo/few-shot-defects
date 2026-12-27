# Few-shot defects

How small can a model be and still find damage in photos if it only gets a few pictures of intact objects?

I was a bit bored and wanted to find out. With 4.4 MB it works well for simple objects and less well for circuit boards or photos with many small parts.

![Three damaged objects and the highlighted spots](results/examples.jpg)

The top row shows damaged objects, the bottom row what the model marks after seeing 6 intact ones. These are selected examples from [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0), cropped, resized and marked.

## How it works

The model divides each photo into 32 x 32 patches and compares every patch of a new photo with the patches from a few photos of intact objects. If there is nothing similar, the patch is highlighted. Photos of damaged objects are not needed.

The method comes from [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529). The model is the first half of EVA-02 Tiny (6 of 12 blocks), trained to imitate DINOv2, which is about 5 times larger.

## Results

Measured on VisA with 10 intact photos per object. I randomly rotated, zoomed and brightened the photos to look hand-held, so the numbers can't be compared with published ones. The hit rate is the share of damaged photos where the most unusual patch lies on the damage or directly next to it.

| Photos | ROC-AUC | Hit rate |
|---|---:|---:|
| Snacks, one object per photo | 0.956 | 91% |
| Circuit boards | 0.873 | 67% |
| Several small objects per photo | 0.789 | 61% |

Two things helped: adding rotated copies of the intact photos and ignoring the background. Together they raise the hit rate by about 4 percentage points, although ROC-AUC on circuit boards drops by 0.02. I chose them on the photos with several small objects. DINOv2 without them reaches 0.963 and 90% on the snacks.

The training didn't measurably help. The same 6 blocks without it do about as well.

More models, confidence intervals and a test on cookies are in [docs/results.md](docs/results.md).

## Limits

The objects have to look alike and lie on a plain background, ideally one per photo. Small or faint damage is often missed. The model marks the most unusual patch in every photo, even if the object is intact. There is no threshold yet for calling something damaged. I have not tested it with phone photos yet.

## Run it

Download [VisA](https://github.com/amazon-science/spot-diff) to `data/visa` first.

```bash
uv sync
uv run pytest
uv run python src/matching_variants.py --data data/visa --split test \
  --models student=models/student.onnx --out data/test.json
```

The snack numbers from the table are in the row `student/rotate+mask`. The training commands are in [docs/results.md](docs/results.md).
