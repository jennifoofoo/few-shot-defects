"""Step 3: compare 8-bit ONNX export settings on the untrained 6-block EVA-02 Tiny baseline (val only).

    uv run python src/export_check_v2.py --data data/visa --out results/distill_v2/export_check.json
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn

from distill_patch import VAL_CATEGORIES
from fewshot_eval import OnnxModel, extract, load_category, score
from patch_student import EvaPatchStudent
from size_sweep import summary, wins


def export_fp32(model: nn.Module, path: Path):
    model = model.eval().cpu()
    x = torch.randn(1, 3, 448, 448)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        x,
        str(path),
        input_names=["image"],
        output_names=["patches"],
        opset_version=18,
        dynamo=False,
    )
    return x


def sensitive_nodes(fp32_path: Path):
    """Return MatMul/Gemm/Conv nodes in patch_embed, final attn proj, or top-level output proj."""
    m = onnx.load(str(fp32_path))
    exclude = []
    for node in m.graph.node:
        if node.op_type not in {"MatMul", "Gemm", "Conv"}:
            continue
        name = node.name
        if (
            name.startswith("/patch_embed/")
            or name.startswith("/proj/")
            or name.startswith("/blocks.5/attn/proj/")
        ):
            exclude.append(name)
    return exclude


def quantize_variant(fp32_path: Path, out_path: Path, per_channel: bool, exclude_sensitive: bool):
    excl = sensitive_nodes(fp32_path) if exclude_sensitive else []
    quantize_dynamic(
        str(fp32_path),
        str(out_path),
        weight_type=QuantType.QUInt8,
        per_channel=per_channel,
        nodes_to_exclude=excl,
    )
    return excl


def eval_val(onnx_path: Path, visa_dir: Path):
    net = OnnxModel(onnx_path)
    res = []
    per_cat = {}
    for c in VAL_CATEGORIES:
        support, test, n_normal, masks = load_category(visa_dir / c)
        fs, ft = extract(net, support), extract(net, test)
        sc, ht = score(fs, ft, n_normal, masks, k=10)
        w, h = wins(sc, n_normal), ht.mean(axis=0)
        res.append((w, h))
        per_cat[c] = [round(float(w.mean()), 4), round(float(np.nanmean(h)), 4)]
    s = summary(res)
    s["mean_score"] = round(0.5 * s["auc"] + 0.5 * s["hit_rate"], 4)
    return s, per_cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/visa"))
    ap.add_argument("--work-dir", type=Path, default=Path("data/distill_v2/export_check"))
    ap.add_argument("--out", type=Path, default=Path("results/distill_v2/export_check.json"))
    args = ap.parse_args()

    model = EvaPatchStudent(n_blocks=6, pretrained=True)
    model.proj = nn.Identity()
    fp32_path = args.work_dir / "eva02_6_fp32.onnx"
    x = export_fp32(model, fp32_path)
    with torch.no_grad():
        y_pt = model.eval().cpu()(x).numpy()

    variants = [
        ("default", False, False),
        ("per_channel", True, False),
        ("exclude_sensitive", False, True),
        ("per_channel_exclude_sensitive", True, True),
    ]

    report = {"variants": {}}
    best_name = None
    best_score = -1.0
    for name, per_ch, excl_sens in variants:
        out_path = args.work_dir / f"eva02_6_{name}.onnx"
        t0 = time.perf_counter()
        excl = quantize_variant(fp32_path, out_path, per_channel=per_ch, exclude_sensitive=excl_sens)
        size_mb = round(out_path.stat().st_size / 1e6, 2)
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        y_q = sess.run(None, {"image": x.numpy()})[0]
        pt_cos = round(float((y_pt * y_q).sum(-1).mean()), 5)
        val_sum, per_cat = eval_val(out_path, args.data)
        dt = round(time.perf_counter() - t0, 1)
        report["variants"][name] = {
            "per_channel": per_ch,
            "exclude_sensitive": excl_sens,
            "excluded_nodes": len(excl),
            "size_mb": size_mb,
            "under_6mb": size_mb <= 6.0,
            "pt_vs_int8_cos": pt_cos,
            "val": val_sum,
            "per_category": per_cat,
            "seconds": dt,
        }
        print(
            f"{name:30s} | {size_mb:.2f} MB | cos={pt_cos:.5f} | "
            f"val AUC={val_sum['auc']:.4f} hit={val_sum['hit_rate']:.4f} mean={val_sum['mean_score']:.4f}",
            flush=True,
        )
        if size_mb <= 6.0 and val_sum["mean_score"] > best_score:
            best_score = val_sum["mean_score"]
            best_name = name

    report["selected"] = best_name
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected export setting: {best_name} (mean_score={best_score:.4f})")


if __name__ == "__main__":
    main()
