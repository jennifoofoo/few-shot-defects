"""Final 3-seed evaluation for distill-v2, including one-time PCB holdout evaluation
and seed-aware paired bootstrap.

Run ONLY after code, checkpoints, and 8-bit exports are frozen and committed:

    uv run python src/eval_distill_v2.py \
      --baseline data/distill_v2/export_check/eva02_6_default.onnx \
      --seeds data/distill_v2/recipe_X_seed42/best_int8.onnx \
              data/distill_v2/recipe_X_seed43/best_int8.onnx \
              data/distill_v2/recipe_X_seed44/best_int8.onnx \
      --out results/distill_v2/final_eval.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from distill_patch import VAL_CATEGORIES
from fewshot_eval import DEVICE, TEST_CATEGORIES, OnnxModel, Teacher, extract, load_category, score
from size_sweep import N_BOOT, paired_difference, summary, wins

HOLDOUT_CATEGORIES = ("pcb1", "pcb2", "pcb3", "pcb4")


def paired_difference_multi_seed(seed_results_list, baseline_results, n_boot=N_BOOT, seed=0):
    """Paired bootstrap resampling both photos (per category) and training seeds."""
    n_seeds = len(seed_results_list)
    if n_seeds == 0:
        raise ValueError("seed_results_list must not be empty")
    rng = np.random.default_rng(seed)

    # Point estimate: mean across seeds minus baseline, averaged across categories
    per_seed_diffs = []
    for sr in seed_results_list:
        d = np.mean(
            [
                (wa.mean() - wb.mean(), np.nanmean(ha) - np.nanmean(hb))
                for (wa, ha), (wb, hb) in zip(sr, baseline_results)
            ],
            axis=0,
        )
        per_seed_diffs.append(d)
    point = np.mean(per_seed_diffs, axis=0)

    boot = np.zeros((n_boot, 2))
    n_cats = len(baseline_results)
    for b in range(n_boot):
        s_idx = rng.integers(0, n_seeds, n_seeds)
        cat_diffs = []
        for c in range(n_cats):
            wb, hb = baseline_results[c]
            i = rng.integers(0, wb.shape[0], wb.shape[0])
            j = rng.integers(0, wb.shape[1], wb.shape[1])
            base_auc = wb[np.ix_(i, j)].mean()
            base_hit = np.nanmean(hb[j])
            seed_aucs = []
            seed_hits = []
            for s in s_idx:
                wa, ha = seed_results_list[s][c]
                seed_aucs.append(wa[np.ix_(i, j)].mean())
                seed_hits.append(np.nanmean(ha[j]))
            cat_diffs.append((np.mean(seed_aucs) - base_auc, np.mean(seed_hits) - base_hit))
        boot[b] = np.mean(cat_diffs, axis=0)

    lo, hi = np.percentile(boot, (2.5, 97.5), axis=0)
    return {
        m: {"difference": round(float(point[k]), 4), "ci95": [round(float(lo[k]), 4), round(float(hi[k]), 4)]}
        for k, m in enumerate(("auc", "hit_rate"))
    }


def eval_categories(net, visa_dir: Path, categories):
    res = []
    per_cat = {}
    for c in categories:
        support, test, n_normal, masks = load_category(visa_dir / c)
        fs, ft = extract(net, support), extract(net, test)
        sc, ht = score(fs, ft, n_normal, masks, k=10)
        w, h = wins(sc, n_normal), ht.mean(axis=0)
        res.append((w, h))
        per_cat[c] = [round(float(w.mean()), 4), round(float(np.nanmean(h)), 4)]
    return res, per_cat


def check_success(holdout_diff, seed_holdout_aucs, baseline_holdout_auc, max_seed_size_mb):
    cond_ci = holdout_diff["auc"]["ci95"][0] > 0.0
    cond_hit = holdout_diff["hit_rate"]["difference"] >= -0.02
    cond_all_seeds = all(a > baseline_holdout_auc for a in seed_holdout_aucs)
    cond_size = max_seed_size_mb <= 6.0
    return {
        "ci_strictly_above_zero": cond_ci,
        "hit_rate_within_2pp": cond_hit,
        "all_three_seeds_beat_baseline": cond_all_seeds,
        "under_6mb": cond_size,
        "passed": bool(cond_ci and cond_hit and cond_all_seeds and cond_size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/visa"))
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--seeds", type=Path, nargs=3, required=True)
    ap.add_argument("--old-student", type=Path, default=Path("models/student_v1.onnx"))
    ap.add_argument("--out", type=Path, default=Path("results/distill_v2/final_eval.json"))
    args = ap.parse_args()

    splits = {
        "holdout": HOLDOUT_CATEGORIES,
        "validation": VAL_CATEGORIES,
        "test": TEST_CATEGORIES,
    }

    models = {
        "baseline_6block_int8": (OnnxModel(args.baseline), round(args.baseline.stat().st_size / 1e6, 2)),
        "old_student_9block_int8": (OnnxModel(args.old_student), round(args.old_student.stat().st_size / 1e6, 2)),
        "dinov2_teacher_fp32": (Teacher().to(DEVICE).eval(), 87.8),
    }
    seed_keys = []
    for idx, p in enumerate(args.seeds, 1):
        k = f"trained_seed_{idx}"
        seed_keys.append(k)
        models[k] = (OnnxModel(p), round(p.stat().st_size / 1e6, 2))

    raw = {m: {} for m in models}
    report = {"splits": {}, "models": {}}

    for m_name, (net, size_mb) in models.items():
        report["models"][m_name] = {"size_mb": size_mb}
        for s_name, cats in splits.items():
            res, per_cat = eval_categories(net, args.data, cats)
            raw[m_name][s_name] = res
            report["models"][m_name][s_name] = summary(res)
            report["models"][m_name][f"{s_name}_per_category"] = per_cat
            print(
                f"{m_name:24s} | {s_name:10s} | AUC={report['models'][m_name][s_name]['auc']:.4f} "
                f"hit={report['models'][m_name][s_name]['hit_rate']:.4f}",
                flush=True,
            )

    report["paired_vs_baseline"] = {}
    for s_name in splits:
        seed_list = [raw[k][s_name] for k in seed_keys]
        base_res = raw["baseline_6block_int8"][s_name]
        report["paired_vs_baseline"][s_name] = {
            "multi_seed": paired_difference_multi_seed(seed_list, base_res),
            "per_seed": {k: paired_difference(raw[k][s_name], base_res) for k in seed_keys},
        }

    base_holdout_auc = report["models"]["baseline_6block_int8"]["holdout"]["auc"]
    seed_holdout_aucs = [report["models"][k]["holdout"]["auc"] for k in seed_keys]
    max_seed_size = max(report["models"][k]["size_mb"] for k in seed_keys)
    report["success_check"] = check_success(
        report["paired_vs_baseline"]["holdout"]["multi_seed"],
        seed_holdout_aucs,
        base_holdout_auc,
        max_seed_size,
    )
    report["verdict"] = "gain" if report["success_check"]["passed"] else "no measurable gain"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("VERDICT:", report["verdict"], json.dumps(report["success_check"]))


if __name__ == "__main__":
    main()
