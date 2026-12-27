"""ROC-AUC on the Industry Biscuit (Cookie) dataset with the ten intact photos listed in results/cookie_test.json.

uv run python src/cookie_eval.py --data data/cookie/IndustryBiscuit --onnx models/student.onnx
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from fewshot_eval import MEAN, SIZE, STD, OnnxModel
from matching_variants import turned, variants

SELECTION = Path(__file__).resolve().parent.parent / "results/cookie_test.json"
N_ORIGINALS = 1225  # the remaining files are rotated copies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--matching", default="rotate+mask", help="plain, rotate+mask, see matching_variants.py")
    args = ap.parse_args()
    model = OnnxModel(args.onnx)

    def photo(name):
        im = Image.open(args.data / "Images" / name).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
        return ((torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255 - MEAN) / STD)[None]

    references = json.loads(SELECTION.read_text())["references"]
    batch = torch.cat([photo(n) for n in references])
    upright, rotated = model(batch), model(turned(batch))

    def photo_score(name):
        d = variants(upright, rotated, model(photo(name)))[args.matching]
        return float(d[0].topk(10).values.mean())

    with open(args.data / "Annotations.csv") as f:
        rows = [(r["file"], r["classDescription"]) for r in csv.DictReader(f)][:N_ORIGINALS]
    rows = [r for r in rows if r[0] not in references]
    scores = np.array([photo_score(n) for n, _ in rows])
    kinds = np.array([k for _, k in rows])
    intact = scores[kinds == "Defect_No"]
    for kind in ("all", "Defect_Shape", "Defect_Object", "Defect_Color"):
        damaged = scores[kinds != "Defect_No"] if kind == "all" else scores[kinds == kind]
        y = np.r_[np.zeros(len(intact)), np.ones(len(damaged))]
        print(
            f"{kind:14s} {len(damaged)} damaged, {len(intact)} intact, AUC {roc_auc_score(y, np.r_[intact, damaged]):.4f}"
        )


if __name__ == "__main__":
    main()
