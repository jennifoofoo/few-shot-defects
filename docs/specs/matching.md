# Matching without training

Date: 2026-12-27, written before the first result.

## Question

Do rotated reference photos, a background mask or smoothing find more defects than plain nearest-patch matching?

## Setup

- Models: old student (9 blocks), distill-v2 recipe C seed 42 and EVA-02 Tiny with 6 blocks without training, all 8-bit ONNX.
- Options: references also rotated by 90, 180 and 270 degrees, patches similar to the photo border ignored, distances averaged over 3 x 3 patches. All 8 combinations.
- Selection: highest mean of ROC-AUC and hit rate on the VisA validation categories, one choice of model and options.
- Final check: 30 new cookie photos (`results/cookie_test_30.json`), drawn with a fixed seed before the first run. Hits are judged by eye without knowing which version produced the picture. The version that is live now is judged on the same photos.
- VisA test and pcb categories are reported but not used for the choice. pcb is no longer an unseen holdout.

## Rule

The chosen version replaces the live one if it finds at least as many of the 30 cookies as the live version.

## Result, added after the measurement

- Chosen: recipe C seed 42 with rotated references and background mask, selection score 0.702. The live version has 0.608.
- Cookies: 26 of 30 hits and 4 unclear for the chosen version, 23 hits, 3 unclear and 4 misses for the live version. The rule is met with either way of counting the unclear ones.
- An error in the background threshold was fixed before the first run. The rules and the photo list were not changed.
