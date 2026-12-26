from pathlib import Path
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_train_manifest import assert_no_visa
from distill_v2 import (
    compute_losses,
    cross_image_nn_loss,
    load_checkpoint,
    load_manifest_by_source,
    save_checkpoint,
)
from eval_distill_v2 import check_success, paired_difference_multi_seed


def test_manifest_excludes_visa():
    with pytest.raises(ValueError):
        assert_no_visa([Path("data/visa/pcb1/Data/Images/Normal/0000.JPG")])
    with pytest.raises(ValueError):
        assert_no_visa([Path("data/COCO/0001.jpg"), Path("data/VISA/candle/0001.jpg")])
    assert_no_visa([Path("data/coco_val2017/0001.jpg"), Path("data/caltech101/0002.jpg")])

    manifest = Path("results/distill_v2/train_manifest.json")
    assert manifest.exists()
    by_source, sha = load_manifest_by_source(manifest)
    assert len(sha) == 64
    assert set(by_source.keys()) == {"coco_val2017", "caltech101", "tudobonus"}
    for paths in by_source.values():
        assert len(paths) > 0
        assert_no_visa(paths)


def test_distill_v2_losses():
    torch.manual_seed(0)
    s = F.normalize(torch.randn(2, 32, 16, requires_grad=True), dim=-1)
    t = F.normalize(torch.randn(2, 32, 16), dim=-1)
    s_pre = F.normalize(torch.randn(2, 32, 8, requires_grad=True), dim=-1)
    anchor_pre = s_pre.detach().clone()

    total, parts = compute_losses(s, t, s_pre=s_pre, anchor_pre=anchor_pre, anchor_weight=0.5, rank_weight=0.5)
    assert torch.isfinite(total)
    assert abs(parts["anchor"]) < 1e-5
    assert parts["rank"] > 0.0
    total.backward()

    # Identical student and teacher should yield near-zero cross-image NN loss
    t2 = F.normalize(torch.randn(4, 32, 16), dim=-1)
    nn_zero = cross_image_nn_loss(t2, t2, n_query=16, n_bank=16)
    assert float(nn_zero) < 1e-5


def test_checkpoint_resume(tmp_path):
    model = nn.Linear(8, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)

    x = torch.randn(2, 8)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
    sched.step()

    ckpt_path = tmp_path / "last.pt"
    history = [{"epoch": 1, "step": 10, "val_int8": {"mean_score": 0.66}}]
    save_checkpoint(ckpt_path, model, opt, sched, epoch=1, step=10, history=history, best_score=0.66)

    model2 = nn.Linear(8, 4)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
    ep, step, hist2, best = load_checkpoint(ckpt_path, model2, opt2, sched2)

    assert ep == 1
    assert step == 10
    assert best == 0.66
    assert hist2 == history
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
    assert sched2.last_epoch == sched.last_epoch


def test_seed_aware_paired_bootstrap_and_success_rule():
    rng = np.random.default_rng(42)
    base_win = rng.uniform(0.5, 0.7, size=(20, 20))
    base_hit = rng.uniform(0.4, 0.6, size=(20,))
    baseline = [(base_win, base_hit), (base_win.copy(), base_hit.copy())]

    # Case 1: all 3 seeds consistently improve over baseline
    better = [
        [(np.clip(base_win + 0.08 + 0.005 * s, 0, 1), np.clip(base_hit + 0.02, 0, 1)) for _ in range(2)]
        for s in range(3)
    ]
    diff_pos = paired_difference_multi_seed(better, baseline, n_boot=400, seed=0)
    assert diff_pos["auc"]["difference"] > 0.05
    assert diff_pos["auc"]["ci95"][0] > 0.0

    # Case 2: seeds match baseline identically -> difference 0, CI [0, 0]
    same = [[(base_win.copy(), base_hit.copy()) for _ in range(2)] for _ in range(3)]
    diff_zero = paired_difference_multi_seed(same, baseline, n_boot=400, seed=0)
    assert diff_zero["auc"]["difference"] == 0.0
    assert diff_zero["auc"]["ci95"] == [0.0, 0.0]

    # Case 3: check_success requires all 4 conditions
    ok = check_success(diff_pos, [0.80, 0.81, 0.82], baseline_holdout_auc=0.75, max_seed_size_mb=4.4)
    assert ok["passed"] is True
    fail_seed = check_success(diff_pos, [0.74, 0.81, 0.82], baseline_holdout_auc=0.75, max_seed_size_mb=4.4)
    assert fail_seed["passed"] is False
    fail_size = check_success(diff_pos, [0.80, 0.81, 0.82], baseline_holdout_auc=0.75, max_seed_size_mb=6.1)
    assert fail_size["passed"] is False
