# More results

The VisA numbers use 10 intact photos per object. I changed the photos a bit to look hand-held, so they can't be compared with published results. The ranges in brackets are 95% intervals.

## Models

Tested on the snacks (cashew, chewinggum, fryum, pipe_fryum). The EVA-02 models are compressed to 8 bit, MobileNet and DINOv2 are not. In 8 bit, DINOv2 has 23.5 MB and reaches 0.963 and 90%. MobileNet drops to 0.638 and 26%.

| Model | ROC-AUC | Hit rate | Size |
|---|---:|---:|---:|
| MobileNetV3-Small | 0.862 [0.829, 0.891] | 70% | 3.7 MB |
| EVA-02 Tiny, 3 blocks | 0.904 [0.878, 0.927] | 84% | 2.9 MB |
| EVA-02 Tiny, 6 blocks | 0.935 [0.915, 0.954] | 88% | 4.3 MB |
| EVA-02 Tiny, 9 blocks | 0.911 [0.885, 0.935] | 83% | 5.8 MB |
| 6 blocks, trained | 0.946 [0.926, 0.964] | 87% | 4.4 MB |
| 6 blocks, trained, with rotation and background removal | 0.956 [0.940, 0.971] | 91% | 4.4 MB |
| DINOv2 ViT-S/14 | 0.967 [0.953, 0.979] | 90% | 87.8 MB |

The trained model has a better ROC-AUC here, but on the circuit boards, which I had kept aside for the final test, there was no clear difference over three training runs (+0.002 ROC-AUC, [-0.013, 0.017]). Details are in the [training report](../results/distill_v2/report.md).

## Rotation and background

| Photos | ROC-AUC without | with | Hit rate without | with |
|---|---:|---:|---:|---:|
| Snacks | 0.946 | 0.956 | 87% | 91% |
| Circuit boards | 0.896 | 0.873 | 63% | 67% |
| Several small objects | 0.770 | 0.789 | 57% | 61% |

Circuit boards get worse in ROC-AUC, probably because their parts always face the same way and rotated copies can hide damage.

## Model size

![Hit rate by model size for small, medium and large defects](../results/size_sweep.png)

With only 2 blocks left, DINOv2 loses the most on small defects. The curves show full-precision accuracy at the 8-bit file size. The student in this chart is an older version with 9 blocks.

## Cookies

I also tried 30 photos of damaged cookies from [another dataset](https://www.kaggle.com/datasets/imonbilk/industry-biscuit-cookie-dataset) and checked them by eye. The model found the damage in 26 of them, the other 4 were unclear.

## Training

```bash
uv run python src/distill_v2.py --recipe C --seed 42
```

This needs VisA in `data/visa` and the training photos: [COCO val2017](https://cocodataset.org/#download) in `data/coco/val2017`, [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) in `data/caltech101/101_ObjectCategories` and [TudoBonus](https://huggingface.co/datasets/TudoBonus/tudobonus) in `data/tudobonus/all_img`. The exact list of photos is in `results/distill_v2/train_manifest.json`.
