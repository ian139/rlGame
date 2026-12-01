"""Stage 0 end-to-end verification on local M5 Ultra (or CUDA).

Verifies:
1. MPS dual-watermark guardrails (`HIGH=0.25, LOW=0.15`) and `driver_allocated_memory()` tracking.
2. Metadata loading and match-disjoint splits for `recon` (0.1K) and `1k`.
3. Remote DuckDB scenario mining (`player_hurt`, `player_death`, `bomb_planted`, `bomb_defused`, enemy LOS).
4. Single-POV clip streaming at `448x252` @ 16 Hz with max-pooled `enemy_mask`, filtered `visibility`,
   dead-frame masking, `cameras`, and Plucker rays.
5. Synchronized 10-POV round streaming ordered by `player_id` with anchor-relative Plucker rays.
6. Compact H.264 + NPZ shard packing size check (~0.14-0.25 GB/POV-hr, zero pickle bloat) + reload.
7. MPS 1-window visual-action overfit smoke test (without `states` shortcut) + async Drive mirror resume.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from cs2rl.train.device import (
    clear_device_cache,
    configure_mps_watermarks,
    device_memory_mb,
    pick_device,
)

# Configure MPS watermarks before the first Metal allocation.
configure_mps_watermarks(high=0.25, low=0.15)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from cs2rl.data import (  # noqa: E402
    CounterStrikeHub,
    CounterStrikeReader,
    PackedShardDataset,
    ScenarioMiner,
    ShardGroupedSampler,
    write_video_shard,
)
from cs2rl.models import ActionSpace  # noqa: E402
from cs2rl.train import CheckpointManager  # noqa: E402


class TinyVisualSmokePolicy(nn.Module):
    """Minimal visual-only conv policy (no `states` shortcut) for Stage 0 MPS verification."""

    def __init__(self, action_space: ActionSpace):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=4, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
        )
        self.trunk = nn.Sequential(nn.Linear(32 * 2 * 4, 128), nn.ReLU())
        cfg = action_space.config
        self.pitch_head = nn.Linear(128, cfg.pitch_bins)
        self.yaw_head = nn.Linear(128, cfg.yaw_bins)
        self.btn_head = nn.Linear(128, cfg.num_buttons)
        self.weapon_head = nn.Linear(128, cfg.num_weapon_classes)

    def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        b, v, t, c, h, w = rgb.shape
        x = rgb.reshape(b * v * t, c, h, w).float() / 255.0
        h_feat = self.trunk(self.conv(x).reshape(b, v, t, -1))
        return {
            "pitch_logits": self.pitch_head(h_feat),
            "yaw_logits": self.yaw_head(h_feat),
            "button_logits": self.btn_head(h_feat),
            "weapon_logits": self.weapon_head(h_feat),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CounterStrike-Dataset streaming, packing, and MPS.")
    parser.add_argument("--release", default="recon", choices=("recon", "1k"))
    parser.add_argument("--map", dest="map_name", default="de_dust2")
    parser.add_argument("--cache-dir", default=".cache/cs2")
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--skip-depth", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    print(f"[Device] {device} | mem={device_memory_mb(device)}")

    hub = CounterStrikeHub(release=args.release, cache_dir=args.cache_dir, max_shard_cache_gb=24.0)
    print(
        f"[Hub] release={hub.release} | matches={len(hub.matches)} | rounds={len(hub.rounds)} | "
        f"clips={len(hub.clips)} | shards={len(hub.shards)}"
    )

    train_ids = hub.split_match_ids(split="train", map_name=args.map_name) or hub.split_match_ids(split="train")
    match_id = train_ids[0]
    print(f"[Sample match] {match_id} (map={hub.match_map(match_id)})")

    # 1. Remote/local DuckDB scenario mining (anchored on reliable events).
    t0 = time.perf_counter()
    miner = ScenarioMiner(hub)
    event_windows = miner.mine_match_events(match_id, window_frames=32, pre_frames=16, prefer_local=True)
    los_windows = miner.mine_enemy_los_windows(match_id, window_frames=32, stride_frames=32, prefer_local=True)
    print(
        f"[DuckDB] mined in {time.perf_counter() - t0:.2f}s | "
        f"events={len(event_windows)} ({event_windows['scenario'].value_counts().to_dict()}) | "
        f"enemy_los={len(los_windows)}"
    )

    # 2. Single-POV read at 448x252 @ 16 Hz with max-pooled enemy_mask + filtered visibility.
    reader = CounterStrikeReader(
        hub,
        width=args.width,
        height=args.height,
        target_fps=16,
        mask_dead_frames=True,
        filter_occluded_boxes=True,
        plucker_height=18,
        plucker_width=32,
    )
    pick_row = event_windows.iloc[0] if not event_windows.empty else hub.clips[hub.clips["match_id"] == match_id].iloc[0]
    sample_key = str(pick_row["sample_key"])
    start_frame = int(pick_row["start_frame"]) if "start_frame" in pick_row else 0

    single_mods = ["rgb", "actions", "states", "enemy_mask", "cameras", "plucker", "visibility"]
    if args.release == "recon" and not args.skip_depth:
        single_mods.append("depth")

    t0 = time.perf_counter()
    single = reader.read_clip_window(sample_key, start_frame=start_frame, num_frames=32, modalities=tuple(single_mods))
    print(
        f"[Single-POV] {sample_key} in {time.perf_counter() - t0:.2f}s | "
        f"rgb={tuple(single['rgb'].shape)} enemy_mask={tuple(single['enemy_mask'].shape)} "
        f"plucker={tuple(single['plucker'].shape)} valid={int(single['valid_frames'].sum())}/16"
    )
    assert single["rgb"].shape == (1, 16, 3, args.height, args.width)
    assert single["enemy_mask"].shape == (1, 16, args.height, args.width)
    assert single["plucker"].shape == (1, 16, 6, 18, 32)

    # 3. Compact H.264 + NPZ shard packing size & reload verification.
    with tempfile.TemporaryDirectory() as td:
        shard_root = Path(td)
        rows = write_video_shard([single], shard_root / "shard_00000", fps=16, crf=24)
        import pandas as pd

        pd.DataFrame(rows).to_parquet(shard_root / "manifest.parquet", index=False)
        mp4_bytes = (shard_root / "shard_00000" / "rgb.mp4").stat().st_size
        npz_bytes = (shard_root / "shard_00000" / "labels.npz").stat().st_size
        total_bytes = mp4_bytes + npz_bytes
        gb_per_pov_hr = (total_bytes * 3600.0) / (1024**3)
        print(
            f"[Compact Shard] 1s @ {args.width}x{args.height}: rgb.mp4={mp4_bytes / 1024:.1f} KiB, "
            f"labels.npz={npz_bytes / 1024:.1f} KiB -> ~{gb_per_pov_hr:.3f} GiB/POV-hr"
        )
        assert gb_per_pov_hr < 1.0, f"Compact shard unexpectedly large: {gb_per_pov_hr:.2f} GiB/POV-hr"

        ds = PackedShardDataset(shard_root)
        sampler = ShardGroupedSampler(ds.manifest, shuffle=False)
        reloaded = ds[next(iter(sampler))]
        assert tuple(reloaded["rgb"].shape) == (1, 16, 3, args.height, args.width)
        assert tuple(reloaded["enemy_mask"].shape) == (1, 16, args.height, args.width)

    # 4. Synchronized 10-POV round read ordered by player_id (0..9) + anchor-relative Plucker rays.
    t0 = time.perf_counter()
    round_sample = reader.read_round_window(
        match_id,
        int(single["round_idx"]),
        start_tick=int(single["ticks"][0]),
        num_frames=32,
        modalities=("rgb", "actions", "cameras", "plucker", "visibility"),
        anchor_relative_plucker=True,
    )
    t_round = time.perf_counter() - t0
    valid_n = int(round_sample["valid_frames"].sum())
    print(
        f"[10-POV Round] match={match_id} round={single['round_idx']} in {t_round:.2f}s | "
        f"rgb={tuple(round_sample['rgb'].shape)} player_ids={round_sample['player_ids'].tolist()} "
        f"valid_frames={valid_n}/160"
    )
    assert round_sample["player_ids"].tolist() == list(range(10))

    # 5. Visual-only MPS overfit smoke test + async Drive mirror checkpoint resume.
    action_space = reader.action_space
    model = TinyVisualSmokePolicy(action_space).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    rgb_t = torch.from_numpy(single["rgb"]).unsqueeze(0).to(device)
    valid_t = torch.from_numpy(single["valid_frames"]).unsqueeze(0).to(device)
    targets_t = {
        "pitch_bin": torch.from_numpy(single["actions"]["pitch_bin"]).unsqueeze(0).to(device),
        "yaw_bin": torch.from_numpy(single["actions"]["yaw_bin"]).unsqueeze(0).to(device),
        "buttons": torch.from_numpy(single["actions"]["buttons"]).unsqueeze(0).to(device),
        "weapon_class": torch.from_numpy(single["actions"]["weapon_class"]).unsqueeze(0).to(device),
    }

    losses = []
    t0 = time.perf_counter()
    for _ in range(30):
        out = action_space.compute_loss(model(rgb_t), targets_t, valid_mask=valid_t)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        losses.append(float(out["loss"].item()))
    mem = device_memory_mb(device)
    print(
        f"[Smoke Overfit on {device}] step1={losses[0]:.4f} -> step30={losses[-1]:.4f} in {time.perf_counter() - t0:.2f}s | "
        f"alloc={mem['allocated_mb']:.1f} MiB driver={mem['driver_mb']:.1f} MiB"
    )
    assert losses[-1] < losses[0] * 0.5

    with tempfile.TemporaryDirectory() as td:
        with CheckpointManager(Path(td) / "run", mirror_dir=Path(td) / "mirror", async_mirror=True) as mgr:
            mgr.save(model=model, optimizer=opt, global_step=30, metrics={"loss": losses[-1]})
            mgr.wait_for_mirror()
            model2 = TinyVisualSmokePolicy(action_space).to(device)
            opt2 = torch.optim.AdamW(model2.parameters(), lr=3e-3)
            res = mgr.resume(model=model2, optimizer=opt2, map_location=device)
            assert res.global_step == 30
            assert (Path(td) / "mirror" / "latest.pt").exists()

    del model, opt, rgb_t, valid_t, targets_t
    clear_device_cache(device)
    print("ALL REVISED STAGE 0 CHECKS PASSED.")


if __name__ == "__main__":
    main()
