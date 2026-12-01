"""Tests for atomic checkpointing, mirror syncing, retention, and exact resume."""

import random

import numpy as np
import torch

from cs2rl.train.checkpoint import CheckpointManager


def _make_model_and_opt():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return model, opt


def test_checkpoint_save_prune_mirror_and_exact_resume(tmp_path):
    run_dir = tmp_path / "run"
    mirror_dir = tmp_path / "drive_mirror"
    with CheckpointManager(
        run_dir,
        mirror_dir=mirror_dir,
        async_mirror=True,
        keep_last=2,
        best_metric_name="val_loss",
        best_mode="min",
    ) as mgr:
        model, opt = _make_model_and_opt()
        for step, val_loss in [(1, 2.0), (2, 1.2), (3, 1.5)]:
            x = torch.randn(4, 8)
            loss = model(x).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            mgr.save(
                model=model,
                optimizer=opt,
                global_step=step,
                epoch=0,
                shard_cursor=step * 10,
                metrics={"val_loss": val_loss},
            )
        mgr.wait_for_mirror()
        best_val = mgr.best_metric

    # Retention pruned step 1, kept steps 2 and 3.
    steps = sorted(p.name for p in run_dir.glob("step_*.pt"))
    assert steps == ["step_00000002.pt", "step_00000003.pt"]
    assert (run_dir / "best.pt").exists()
    assert (mirror_dir / "latest.pt").exists()
    assert (mirror_dir / "best.pt").exists()
    assert best_val == 1.2

    # Save exact RNG continuation after step 3.
    expected_torch = torch.randn(4)
    expected_np = np.random.randn(4)
    expected_py = random.random()

    # Resume into a fresh model/optimizer from mirror only (simulating fresh Colab VM).
    model2, opt2 = _make_model_and_opt()
    mgr2 = CheckpointManager(tmp_path / "fresh_vm_run", mirror_dir=mirror_dir)
    state = mgr2.resume(model=model2, optimizer=opt2, restore_rng=True)
    assert state.global_step == 3
    assert state.shard_cursor == 30
    assert state.best_metric == 1.2

    for p1, p2 in zip(model.parameters(), model2.parameters()):
        torch.testing.assert_close(p1, p2)

    # RNG state resumes identically.
    torch.testing.assert_close(torch.randn(4), expected_torch)
    np.testing.assert_allclose(np.random.randn(4), expected_np)
    assert random.random() == expected_py
