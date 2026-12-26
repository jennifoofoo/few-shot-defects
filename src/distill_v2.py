"""Distill DINOv2 ViT-S/14 patch features into 6-block EVA-02 Tiny (distill-v2).

Uses only the pre-registered non-VisA manifest (results/distill_v2/train_manifest.json)
and selects exclusively on VisA validation categories (macaroni1, macaroni2, capsules, candle).

    uv run python src/distill_v2.py --recipe A --seed 42
"""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from distill_patch import VAL_CATEGORIES
from fewshot_eval import MEAN, STD, OnnxModel, Teacher, extract, load_category, score
from patch_student import EvaPatchStudent
from size_sweep import summary, wins

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_manifest_by_source(manifest_path: Path):
    """Load training paths grouped by source, asserting no VisA paths exist."""
    data = json.loads(manifest_path.read_text())
    by_source = {}
    for item in data["images"]:
        rel = item["path"]
        if "visa" in rel.lower().replace("\\", "/").split("/"):
            raise ValueError(f"VisA path found in manifest: {rel}")
        by_source.setdefault(item["source"], []).append(Path(rel))
    if not by_source:
        raise ValueError("Empty training manifest")
    return by_source, data["manifest_sha256"]


class SmallObjectPad:
    """With probability p, shrink image onto a neutral border so objects occupy less of the frame."""

    def __init__(self, p: float = 0.5, scale_range=(0.4, 0.75)):
        self.p = p
        self.scale_range = scale_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale_range)
        nw, nh = max(32, int(w * s)), max(32, int(h * s))
        small = img.resize((nw, nh), Image.BILINEAR)
        # Sample border fill from image corners to avoid stark synthetic edges
        bg = img.resize((1, 1), Image.BILINEAR).getpixel((0, 0))
        canvas = Image.new("RGB", (w, h), bg)
        ox = random.randint(0, max(0, w - nw))
        oy = random.randint(0, max(0, h - nh))
        canvas.paste(small, (ox, oy))
        return canvas


def make_transform(small_objects: bool = False):
    ops = []
    if small_objects:
        ops.append(SmallObjectPad(p=0.5, scale_range=(0.4, 0.75)))
        crop_scale = (0.3, 1.0)
    else:
        crop_scale = (0.6, 1.0)
    ops.extend([
        transforms.RandomResizedCrop(448, scale=crop_scale, ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomApply([transforms.RandomRotation(15)], p=0.4),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return transforms.Compose(ops)


class BalancedManifestDataset(Dataset):
    def __init__(self, by_source: dict[str, list[Path]], steps_per_epoch: int, batch_size: int, transform):
        self.sources = sorted(by_source.keys())
        self.pools = [by_source[k] for k in self.sources]
        missing = [str(p) for pool in self.pools for p in pool if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} manifest training images are missing (first: {missing[0]})"
            )
        self.length = steps_per_epoch * batch_size
        self.transform = transform

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        pool = self.pools[idx % len(self.pools)]
        last_err = None
        for _ in range(5):
            path = pool[random.randrange(len(pool))]
            try:
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                return self.transform(img)
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Failed to load training image from source {self.sources[idx % len(self.pools)]}") from last_err


def forward_with_pre_proj(student: EvaPatchStudent, x: torch.Tensor):
    """Return (projected_l2 [B, 1024, D], pre_proj_l2 [B, 1024, 192])."""
    h = student.net.patch_embed(x)
    h, _ = student.net._pos_embed(h)
    rope = student.rope_fp16.to(h.dtype)
    for blk in student.net.blocks:
        h = blk(h, rope=rope)
    h = student.net.norm(h)
    patches = h[:, 1:]
    pre_l2 = F.normalize(patches, dim=-1)
    proj_l2 = F.normalize(student.proj(patches), dim=-1)
    return proj_l2, pre_l2


def cross_image_nn_loss(s_feats: torch.Tensor, t_feats: torch.Tensor, n_query: int = 64, n_bank: int = 256, temp: float = 0.1):
    """Cross-image 1-NN similarity & soft-neighborhood ranking loss across images in a batch."""
    b, n, d = s_feats.shape
    if b < 2:
        return s_feats.new_tensor(0.0)
    device = s_feats.device
    q_idx = torch.randint(0, n, (n_query,), device=device)
    # Pair each image b with the cyclically shifted batch as the cross-image bank
    s_other = torch.roll(s_feats, shifts=1, dims=0)
    t_other = torch.roll(t_feats, shifts=1, dims=0)
    k_idx = torch.randint(0, n, (n_bank,), device=device)

    sq = s_feats[:, q_idx, :]  # [B, Q, D]
    tq = t_feats[:, q_idx, :]
    sk = s_other[:, k_idx, :]  # [B, K, D]
    tk = t_other[:, k_idx, :]

    sim_s = torch.bmm(sq, sk.transpose(1, 2))  # [B, Q, K]
    sim_t = torch.bmm(tq, tk.transpose(1, 2))

    # 1) Match nearest-neighbor similarity directly (PatchCore/AnomalyDINO score)
    loss_max = F.smooth_l1_loss(sim_s.max(dim=-1).values, sim_t.max(dim=-1).values)
    # 2) Match soft neighborhood ranking over cross-image patches
    p_t = F.softmax(sim_t / temp, dim=-1)
    log_p_s = F.log_softmax(sim_s / temp, dim=-1)
    loss_kl = F.kl_div(log_p_s, p_t, reduction="batchmean") / n_query
    return loss_max + 0.5 * loss_kl


def compute_losses(
    s_feats: torch.Tensor,
    t_feats: torch.Tensor,
    s_pre: torch.Tensor | None = None,
    anchor_pre: torch.Tensor | None = None,
    anchor_weight: float = 0.0,
    rank_weight: float = 0.0,
    cos_weight: float = 1.0,
):
    total = s_feats.new_tensor(0.0)
    parts = {}
    if cos_weight > 0.0:
        cos_sim = (s_feats * t_feats).sum(dim=-1)
        loss_cos = (1.0 - cos_sim).mean()
        total = total + cos_weight * loss_cos
        parts["cos"] = float(loss_cos.detach().item())

    flat_s = s_feats.reshape(-1, s_feats.shape[-1])
    flat_t = t_feats.reshape(-1, t_feats.shape[-1])
    idx = torch.randint(0, flat_s.shape[0], (min(256, flat_s.shape[0]),), device=s_feats.device)
    gs = flat_s[idx] @ flat_s[idx].T
    gt = flat_t[idx] @ flat_t[idx].T
    loss_rel = F.smooth_l1_loss(gs, gt)

    i_idx = torch.randint(0, s_feats.shape[1], (min(128, s_feats.shape[1]),), device=s_feats.device)
    si = s_feats[:, i_idx, :]
    ti = t_feats[:, i_idx, :]
    loss_intra = F.smooth_l1_loss(si @ si.transpose(1, 2), ti @ ti.transpose(1, 2))

    total = total + 0.5 * loss_rel + 0.5 * loss_intra
    parts["rel"] = float(loss_rel.detach().item())
    parts["intra"] = float(loss_intra.detach().item())

    if anchor_weight > 0.0 and s_pre is not None and anchor_pre is not None:
        loss_anchor = (1.0 - (s_pre * anchor_pre).sum(dim=-1)).mean()
        total = total + anchor_weight * loss_anchor
        parts["anchor"] = float(loss_anchor.detach().item())

    if rank_weight > 0.0:
        loss_rank = cross_image_nn_loss(s_feats, t_feats)
        total = total + rank_weight * loss_rank
        parts["rank"] = float(loss_rank.detach().item())

    return total, parts


def export_int8_default(student: EvaPatchStudent, out_onnx: Path, tmp_fp32: Path):
    """Export 6-block student using the Step 3 selected 8-bit setting (default QUInt8)."""
    is_id = isinstance(student.proj, nn.Identity)
    out_dim = 192 if is_id else student.proj.out_features
    m = EvaPatchStudent(n_blocks=student.n_blocks, out_dim=out_dim, pretrained=False)
    if is_id:
        m.proj = nn.Identity()
    m.load_state_dict(student.state_dict())
    m.eval().cpu()
    x = torch.randn(1, 3, 448, 448)
    tmp_fp32.parent.mkdir(parents=True, exist_ok=True)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        m, x, str(tmp_fp32),
        input_names=["image"], output_names=["patches"],
        opset_version=18, dynamo=False,
    )
    quantize_dynamic(str(tmp_fp32), str(out_onnx), weight_type=QuantType.QUInt8, per_channel=False)
    tmp_fp32.unlink(missing_ok=True)
    return round(out_onnx.stat().st_size / 1e6, 2)


@torch.no_grad()
def eval_val_pytorch(student: nn.Module, visa_dir: Path):
    student.eval()
    res = []
    per_cat = {}
    for c in VAL_CATEGORIES:
        support, test, n_normal, masks = load_category(visa_dir / c)
        fs = extract(student, support)
        ft = extract(student, test)
        sc, ht = score(fs, ft, n_normal, masks, k=10)
        w, h = wins(sc, n_normal), ht.mean(axis=0)
        res.append((w, h))
        per_cat[c] = [round(float(w.mean()), 4), round(float(np.nanmean(h)), 4)]
    s = summary(res)
    s["mean_score"] = round(0.5 * s["auc"] + 0.5 * s["hit_rate"], 4)
    return s, per_cat


def eval_val_onnx(onnx_path: Path, visa_dir: Path):
    net = OnnxModel(onnx_path)
    res = []
    per_cat = {}
    for c in VAL_CATEGORIES:
        support, test, n_normal, masks = load_category(visa_dir / c)
        fs = extract(net, support)
        ft = extract(net, test)
        sc, ht = score(fs, ft, n_normal, masks, k=10)
        w, h = wins(sc, n_normal), ht.mean(axis=0)
        res.append((w, h))
        per_cat[c] = [round(float(w.mean()), 4), round(float(np.nanmean(h)), 4)]
    s = summary(res)
    s["mean_score"] = round(0.5 * s["auc"] + 0.5 * s["hit_rate"], 4)
    return s, per_cat


def recipe_config(recipe: str, base_for_d: str = "B"):
    cfg = {
        "backbone_lr": 3e-4,
        "proj_lr": 3e-4,
        "anchor_weight": 0.0,
        "rank_weight": 0.0,
        "cos_weight": 1.0,
        "identity_proj": False,
        "small_objects": False,
    }
    r = recipe.upper()
    if r == "A":
        return cfg
    if r == "B":
        cfg.update(backbone_lr=5e-5, proj_lr=3e-4, anchor_weight=0.5)
        return cfg
    if r == "C":
        cfg.update(backbone_lr=5e-5, proj_lr=3e-4, anchor_weight=0.5, rank_weight=0.5)
        return cfg
    if r == "D":
        cfg = recipe_config(base_for_d)
        cfg["small_objects"] = True
        return cfg
    if r == "E":
        # 192-dim identity head + pure relational/neighborhood distillation (pre-registered)
        cfg.update(
            backbone_lr=3e-5,
            proj_lr=0.0,
            anchor_weight=0.5,
            rank_weight=0.5,
            cos_weight=0.0,
            identity_proj=True,
        )
        return cfg
    raise ValueError(f"Unknown recipe: {recipe}")


def save_checkpoint(path: Path, student, optimizer, scheduler, epoch: int, step: int, history: list, best_score: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "step": step,
        "model": student.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "best_score": best_score,
    }, path)


def load_checkpoint(path: Path, student, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    student.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["step"], ckpt.get("history", []), ckpt.get("best_score", -1.0)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True, choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--base-for-d", default="B", choices=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--manifest", type=Path, default=Path("results/distill_v2/train_manifest.json"))
    ap.add_argument("--visa-dir", type=Path, default=Path("data/visa"))
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    cfg = recipe_config(args.recipe, base_for_d=args.base_for_d)
    run_dir = args.run_dir or Path(f"data/distill_v2/recipe_{args.recipe}_seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"results/distill_v2/recipe_{args.recipe}_seed{args.seed}.json")

    by_source, manifest_sha = load_manifest_by_source(args.manifest)
    print(
        f"Recipe {args.recipe} | seed={args.seed} | cfg={cfg} | manifest={manifest_sha[:12]} | device={DEVICE}",
        flush=True,
    )

    teacher = Teacher().to(DEVICE).eval()
    student = EvaPatchStudent(n_blocks=6, out_dim=384, pretrained=True).to(DEVICE)
    if cfg["identity_proj"]:
        student.proj = nn.Identity()

    anchor_backbone = None
    if cfg["anchor_weight"] > 0.0:
        anchor_backbone = EvaPatchStudent(n_blocks=6, out_dim=384, pretrained=True).to(DEVICE).eval()
        for p in anchor_backbone.parameters():
            p.requires_grad_(False)

    backbone_params = [p for n, p in student.named_parameters() if not n.startswith("proj.")]
    proj_params = list(student.proj.parameters())
    if cfg["identity_proj"] or not proj_params:
        param_groups = [{"params": backbone_params, "lr": cfg["backbone_lr"]}]
    elif cfg["backbone_lr"] == 0.0:
        for p in backbone_params:
            p.requires_grad_(False)
        param_groups = [{"params": proj_params, "lr": cfg["proj_lr"]}]
    else:
        param_groups = [
            {"params": backbone_params, "lr": cfg["backbone_lr"]},
            {"params": proj_params, "lr": cfg["proj_lr"]},
        ]

    total_steps = args.epochs * args.steps_per_epoch
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    ckpt_last = run_dir / "last.pt"
    ckpt_best = run_dir / "best.pt"
    best_onnx = run_dir / "best_int8.onnx"

    start_epoch = 1
    global_step = 0
    history = []
    best_score = -1.0

    if args.resume and ckpt_last.exists():
        last_epoch, global_step, history, best_score = load_checkpoint(ckpt_last, student, optimizer, scheduler)
        start_epoch = last_epoch + 1
        print(f"Resumed from epoch {last_epoch}, step {global_step}, best_score={best_score:.4f}", flush=True)
    else:
        # Step 0 evaluation (PyTorch + 8-bit ONNX)
        t0 = time.perf_counter()
        fp32_val, fp32_cat = eval_val_pytorch(student, args.visa_dir)
        step0_onnx = run_dir / "epoch0_int8.onnx"
        size_mb = export_int8_default(student, step0_onnx, run_dir / "tmp_fp32.onnx")
        int8_val, int8_cat = eval_val_onnx(step0_onnx, args.visa_dir)
        rec = {
            "epoch": 0,
            "step": 0,
            "loss": None,
            "size_mb": size_mb,
            "val_fp32": fp32_val,
            "val_int8": int8_val,
            "per_category_int8": int8_cat,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        best_score = int8_val["mean_score"]
        torch.save(student.state_dict(), ckpt_best)
        best_onnx.write_bytes(step0_onnx.read_bytes())
        print(
            f"Epoch 0 (step 0) | FP32 AUC={fp32_val['auc']:.4f} hit={fp32_val['hit_rate']:.4f} | "
            f"INT8 ({size_mb:.2f} MB) AUC={int8_val['auc']:.4f} hit={int8_val['hit_rate']:.4f} "
            f"mean={int8_val['mean_score']:.4f}",
            flush=True,
        )

    tf = make_transform(small_objects=cfg["small_objects"])
    ds = BalancedManifestDataset(by_source, args.steps_per_epoch, args.batch_size, tf)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=(DEVICE == "cuda"), drop_last=True)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        student.train()
        running_loss = 0.0
        for step_in_epoch, imgs in enumerate(dl, 1):
            imgs = imgs.to(DEVICE, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                t_feats = teacher(imgs)
                anchor_pre = None
                if anchor_backbone is not None:
                    _, anchor_pre = forward_with_pre_proj(anchor_backbone, imgs)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                s_feats, s_pre = forward_with_pre_proj(student, imgs)
                loss, _ = compute_losses(
                    s_feats, t_feats,
                    s_pre=s_pre, anchor_pre=anchor_pre,
                    anchor_weight=cfg["anchor_weight"],
                    rank_weight=cfg["rank_weight"],
                    cos_weight=cfg["cos_weight"],
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            running_loss += float(loss.detach().item())

        avg_loss = round(running_loss / max(1, args.steps_per_epoch), 5)
        fp32_val, _ = eval_val_pytorch(student, args.visa_dir)
        ep_onnx = run_dir / f"epoch{epoch}_int8.onnx"
        size_mb = export_int8_default(student, ep_onnx, run_dir / "tmp_fp32.onnx")
        int8_val, int8_cat = eval_val_onnx(ep_onnx, args.visa_dir)
        dt = round(time.perf_counter() - t0, 1)

        rec = {
            "epoch": epoch,
            "step": global_step,
            "loss": avg_loss,
            "size_mb": size_mb,
            "val_fp32": fp32_val,
            "val_int8": int8_val,
            "per_category_int8": int8_cat,
            "seconds": dt,
        }
        history.append(rec)

        if int8_val["mean_score"] > best_score:
            best_score = int8_val["mean_score"]
            torch.save(student.state_dict(), ckpt_best)
            best_onnx.write_bytes(ep_onnx.read_bytes())

        save_checkpoint(ckpt_last, student, optimizer, scheduler, epoch, global_step, history, best_score)
        print(
            f"Epoch {epoch}/{args.epochs} (step {global_step}) | loss={avg_loss:.4f} | "
            f"FP32 AUC={fp32_val['auc']:.4f} hit={fp32_val['hit_rate']:.4f} | "
            f"INT8 ({size_mb:.2f} MB) AUC={int8_val['auc']:.4f} hit={int8_val['hit_rate']:.4f} "
            f"mean={int8_val['mean_score']:.4f} | {dt:.0f}s",
            flush=True,
        )

    out = {
        "recipe": args.recipe,
        "base_for_d": args.base_for_d if args.recipe == "D" else None,
        "seed": args.seed,
        "config": cfg,
        "manifest_sha256": manifest_sha,
        "best_val_int8_mean_score": best_score,
        "history": history,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {log_path} (best INT8 val mean_score={best_score:.4f})")


if __name__ == "__main__":
    main()
