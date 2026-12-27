"""Compares ways of matching patches without training: rotated references, background mask, smoothing.

    uv run python src/matching_variants.py --data data/visa --split validation \
        --models old=data/old_student.onnx --out results/matching_validation.json
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fewshot_eval import (
    GRID,
    N_DRAWS,
    TEST_CATEGORIES,
    VAL_CATEGORIES,
    OnnxModel,
    defect_patches,
    distances,
    extract,
    load_category,
)
from size_sweep import paired_difference, summary, wins

SPLITS = {
    "validation": VAL_CATEGORIES,
    "test": TEST_CATEGORIES,
    "holdout": ["pcb1", "pcb2", "pcb3", "pcb4"],
}
K = 10


def otsu(values, bins=128):
    """Threshold that separates values into two groups with the largest between-group variance."""
    counts, edges = np.histogram(values, bins)
    centers = (edges[:-1] + edges[1:]) / 2
    below = np.cumsum(counts)[:-1]
    above = counts.sum() - below
    total = np.cumsum(counts * centers)
    mean_below = total[:-1] / np.maximum(below, 1)
    mean_above = (total[-1] - total[:-1]) / np.maximum(above, 1)
    between = below * above * (mean_below - mean_above) ** 2
    # Every threshold inside an empty gap is equally good, take the middle one.
    return edges[1:-1][between >= between.max() * (1 - 1e-9)].mean()


def background(f_ref, f_test):
    """Test patches that look like the outer ring of the reference photos. Unknown objects do not count as background."""
    ring = torch.ones(GRID, GRID, dtype=torch.bool)
    ring[1:-1, 1:-1] = False
    prototype = F.normalize(f_ref[:, ring.flatten()].flatten(0, 1).mean(0), dim=0)
    return f_test @ prototype > otsu((f_ref @ prototype).flatten().numpy())


def smooth(d):
    """Mean over 3 x 3 patches."""
    return F.avg_pool2d(d.view(-1, 1, GRID, GRID), 3, 1, 1, count_include_pad=False).flatten(1)


def variants(f_ref, f_ref_turned, f_test):
    """Distance maps [photos, 1024] for every combination of the three options."""
    plain = distances(f_test, f_ref.flatten(0, 1))
    turned = torch.minimum(plain, distances(f_test, f_ref_turned.flatten(0, 1)))
    is_background = background(f_ref, f_test)
    out = {}
    for rot, mask, blur in product((0, 1), repeat=3):
        d = turned if rot else plain
        d = d.masked_fill(is_background, 0) if mask else d
        name = "+".join(n for n, on in (("rotate", rot), ("mask", mask), ("smooth", blur)) if on) or "plain"
        out[name] = smooth(d) if blur else d
    return out


def turned(x):
    """The photos rotated by 90, 180 and 270 degrees."""
    return torch.cat([torch.rot90(x, k, (2, 3)) for k in (1, 2, 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path.onnx")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    models = {n: OnnxModel(p) for n, p in (m.split("=", 1) for m in args.models)}
    results = {}
    for c in SPLITS[args.split]:
        support, test, n_normal, masks = load_category(args.data / c)
        patches = [defect_patches(m) for m in masks]
        for name, net in models.items():
            f_test, f_support = extract(net, test), extract(net, support)
            f_turned = extract(net, turned(support)).view(3, len(support), *f_support.shape[1:])
            scores, hits = {}, {}
            for draw in range(N_DRAWS):
                pick = slice(draw * 10, draw * 10 + K)
                for v, d in variants(f_support[pick], f_turned[:, pick].flatten(0, 1), f_test).items():
                    scores.setdefault(v, []).append(d.topk(10, dim=1).values.mean(dim=1).numpy())
                    hot = d[n_normal:].argmax(dim=1).tolist()
                    hits.setdefault(v, []).append([np.nan if m is None else float(m[h]) for m, h in zip(patches, hot)])
            for v in scores:
                results.setdefault(f"{name}/{v}", []).append(
                    (wins(np.array(scores[v]), n_normal), np.array(hits[v]).mean(axis=0))
                )
            print(c, name, "done", flush=True)

    out = {}
    for key, r in results.items():
        s = summary(r)
        s["selection_score"] = round((s["auc"] + s["hit_rate"]) / 2, 4)
        if not key.endswith("/plain"):
            s["minus_plain"] = paired_difference(r, results[key.split("/")[0] + "/plain"])
        out[key] = s
        print(f"{key:28s} AUC {s['auc']:.3f} hit {s['hit_rate']:.1%} score {s['selection_score']:.4f}")
    args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
