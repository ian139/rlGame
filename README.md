# rlGame (cs2rl)

Multi-agent action modeling, offline RL, and synchronized multi-view world modeling on [CounterStrike-Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) (`CounterStrike-0.1K` / `CounterStrike-1K` / `CounterStrike-25K`).

## Goals

Two research tracks built on a single shared data and representation backbone:

1. **Track 1 (Primary): Visual Action Model + Offline RL.** Address OpenP2P's zero-damage imitation result by pairing event-balanced sampling, 16 Hz factorized mouse/button heads (`max_yaw_deg=90, mu=80`), training-only auxiliary grounding (unoccluded 2D enemy boxes and max-pooled enemy masks, with no state shortcut), and advantage-weighted behavioral cloning (AWR + BC anchor) backed by a privileged 10-player `(V, Q)` IQL critic.
2. **Track 2 (Secondary): Synchronized Multi-View World Model.** Train an action- and camera-conditioned factorized `FactDiT` + Diffusion Forcing latent world model over synchronized multi-POV gameplay (`V = 2..10`) at `256x144` @ 8 Hz using `cameras.parquet` anchor-relative Plucker rays, `fx` zoom, masks, and `recon` 16-bit depth.

## Compute Split

- **Local (Apple M5 Ultra, 96 GB MPS, 0 CU):** development, dataset verification, DuckDB scenario mining, Stage 1 Parquet-only privileged `(V, Q)` IQL critic training, compact H.264/NPZ shard packing, and Stage 2a Dust II ablations (`ViT-S`).
- **Cloud (Google Colab, 2,000 CU, A100/H100):** Stage 2b full 8-map `1k` policy + AWR training and Stage 3 single- and multi-POV `FactDiT` world models with asynchronous Drive checkpointing and resume.

On Apple Silicon MPS (PyTorch 2.15), always set both watermarks together so oversize allocations fail fast rather than wiring unified memory:

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15 uv run python scripts/verify_data.py
```

## Milestones

| Stage | Scope | Pass bar |
|---|---|---|
| **0. Shared Data Backbone** | Cross-platform HF reader, DuckDB miner, `player_id`-aligned 10-POV loader, H.264/NPZ shard packer, async Drive checkpointing, MPS guardrails | Unit tests pass; live `recon`/`1k` streaming + H.264 shard packing + MPS smoke overfit verified |
| **1. Privileged Critic & Offline Eval** | 16 Hz team-grouped 10-player `(V, Q)` SetIQLCritic and 4-slice held-out benchmark across 42 `1k` `test` matches (Objective anchored on `bomb_planted`/`bomb_defused` grading `fire \| use`) | Beats `0.8308` trivial heuristic on early/mid-round ROC-AUC; clear advantage separation between winning duels and whiffs |
| **1.5. Interactive Replay Viewer** | Local HTTP replay & telemetry inspector (`sandbox.py`) with 2D radar, 3D map, Stage 1 critic curves, and pluggable `OverlayProvider` / `RolloutProvider` hooks | Cached rounds play smoothly with live critic diagnostics and map geometry |
| **2. Visual Action Model + AWR** | `448x252` (`DINOv2-S`) / `512x288` (`ViT-S`) visual-only policy (no `states` input), unconfounded `(a) < (b1) < (b2) < (c)` ablations with clipped AWR + BC anchor | Monotonic improvement on Active Duel and Damage/Kill Initiation slices + diagnostic crosshair/fire MP4s |
| **3. Multi-View World Model** | `256x144` @ 8 Hz `FactDiT` + Diffusion Forcing + continuous `(dp, dy)` + `is_scoped`/`fx` + anchor-relative Plucker rays + co-visible oversampling | Beats MIRA's 14.2% action EPE drop (3a); significant synced multi-view gain & cross-view reprojection IoU across 3+ seeds (3b) |
| **3c. Take-Over Sandbox** | `DreamedRolloutProvider` (`sandbox_rollout.py`) behind the viewer's `/api/rollout/branch`: Branch Here from any tick and player under `stage2_bot` / `random` / `noop`, other 9 players replay recorded actions; `mock` engine by default, `launch_sandbox.py --world-checkpoint runs/stage3/stage3b_synced_v10/best.pt --world-latents-dir .cache/stage3_latents --allow-unsafe-pickle` switches to Stage 3b `FactDiT` (needs the `world` extra and packed latents for the round; ~1 s per 8 Hz step on MPS, so raise `--rollout-timeout` past 120 s for horizons over ~110 steps) | Interactive human or bot branching from any cached round tick inside the viewer |
| **4. Dreamed RL Sandbox** | Plug-and-play Gym-style environment (`cs2rl.env`), vectorized GPU stepping, dual-score anti-exploit benchmark, and hosted bot sandbox ([plan](docs/stage4_dreamed_rl_env.md)) | Stable closed-loop rollouts up to 20 s, reproducible dual-score leaderboard, and external bot plug-in support |

## Quickstart

```bash
# Install environment (macOS arm64 MPS or Linux CUDA)
uv sync --extra dev

# Run the fast test suite during development
uv run pytest -n auto -m "not slow"

# Run the full suite, including slow integration tests
uv run pytest -n auto

# Verify live streaming, H.264 shard packing, and MPS watermarked smoke test
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15 \
  uv run python scripts/verify_data.py --release recon --map de_dust2 --skip-depth
```

## References

- Project page: https://arnieramesh.com/counterstrike/
- Paper: https://arnieramesh.com/counterstrike/paper/counterstrike-25k.pdf
- Upstream dataset pipeline: https://github.com/AnirudhhRamesh/CounterStrike-Dataset
- Hugging Face dataset: https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset
