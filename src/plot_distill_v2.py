"""Plot Step 4 validation curves (ROC-AUC, hit rate, FP32 vs 8-bit INT8) against training steps.

    uv run python src/plot_distill_v2.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    out_dir = Path("results/distill_v2")
    export_check = json.loads((out_dir / "export_check.json").read_text())
    base = export_check["variants"]["default"]["val"]

    recipes = ["A", "B", "C", "D", "E"]
    colors = {"A": "#888888", "B": "#2b6cb0", "C": "#c2357d", "D": "#d97706", "E": "#2f855a"}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharex=True)
    for r in recipes:
        p = out_dir / f"recipe_{r}_seed42.json"
        if not p.exists():
            continue
        hist = json.loads(p.read_text())["history"]
        steps = [h["step"] for h in hist]
        auc_int8 = [h["val_int8"]["auc"] for h in hist]
        hit_int8 = [h["val_int8"]["hit_rate"] for h in hist]
        auc_fp32 = [h["val_fp32"]["auc"] for h in hist]
        mean_int8 = [h["val_int8"]["mean_score"] for h in hist]

        axes[0].plot(steps, auc_int8, marker="o", color=colors[r], label=f"Recipe {r} (INT8)")
        axes[0].plot(steps, auc_fp32, linestyle=":", color=colors[r], alpha=0.55)
        axes[1].plot(steps, hit_int8, marker="o", color=colors[r], label=f"Recipe {r}")
        axes[2].plot(steps, mean_int8, marker="o", color=colors[r], label=f"Recipe {r}")

    axes[0].axhline(base["auc"], color="black", linestyle="--", linewidth=1, label="6-block baseline (INT8)")
    axes[1].axhline(base["hit_rate"], color="black", linestyle="--", linewidth=1)
    axes[2].axhline(base["mean_score"], color="black", linestyle="--", linewidth=1)

    axes[0].set_title("Validation ROC-AUC (dotted = FP32)")
    axes[1].set_title("Validation Hit Rate (INT8)")
    axes[2].set_title("Selection Score: 0.5 AUC + 0.5 Hit (INT8)")
    for ax in axes:
        ax.set_xlabel("Training steps")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path = out_dir / "val_curves.png"
    fig.savefig(out_path, dpi=160)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
