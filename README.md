# rlGame (cs2rl)

A pixel-only Counter-Strike 2 agent: it sees the game screen, moves the mouse and presses keys, and is trained from human gameplay, a scripted and sim-trained teacher, and the live game.

## Goal

An agent that holds up against real human players and plays like a good player in its own right, without looking like a bot. Built-in bots are a measuring stick along the way. Dust II first, all maps eventually.

## How it is built

One policy (`VisualActionPolicy`: DINOv2-S vision backbone, a causal temporal transformer over 16 frames at 16 Hz, binned mouse pitch/yaw, 12 buttons, weapon selection; about 35M parameters) trained in three stages that feed each other:

1. **Human-data pretraining.** Imitation of professional gameplay from [CounterStrike-Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) (`1k` across eight maps, `10k` Dust II), with the previous-action input disabled, outcome-weighted steps and expected-value aim decoding so the model learns to act from what it sees. Runs on the university HPC cluster.
2. **Live fine-tuning.** DAgger on real CS2 clients: a teacher that only uses what a player could know labels every frame, the student plays part of the time, and labelled data accumulates across runs. Clients run HUD-free to match the dataset. Checkpoints are compared with an interleaved A/B evaluation (`scripts/eval_ab.py`), 256 or more episodes per arm.
3. **Fast simulator.** A headless Rust simulator of CS2 movement, line of sight and combat (`rust/cs2sim_core`, hundreds of thousands of env-steps per second), validated against live recordings. It produces the teachers (scripted, and learned by self-play), serves as a quick lab for training recipes, and connects to the live game through an observation bridge.

Earlier offline work in this repo, still used: a privileged state critic, a multi-view latent world model and a replay sandbox (see "Offline stages" below).

## Layout

| Path | What it holds |
|---|---|
| `src/cs2rl/models` | Policy, action space, critic, world model |
| `src/cs2rl/data`, `src/cs2rl/train` | Dataset reader, shard packing, offline training |
| `src/cs2rl/live` | Live CS2 environment, bridge protocol, DAgger, PPO, scenarios |
| `src/cs2rl/sim`, `rust/cs2sim_core` | Fast simulator, scripted teachers, live bridge, human-prior experiments |
| `cs2_plugin` | Server plugin that exposes game state to the trainer |
| `scripts` | Training, evaluation, fleet launch and provisioning, sim checks |
| `configs` | Training and environment configs |
| `docs` | Design notes: `gamesense_roadmap.md`, `stage4_dreamed_rl_env.md` |
| `TODO.md` | ML/agent goals, priorities, results and decisions for every agent thread |
| `GAME_TODO.md` | Game goals: movement, menus, rendering, multiplayer, cases |

Status lives in `TODO.md` (ML/agent) and `GAME_TODO.md` (game), not here.

## Compute

- **Local (Apple Silicon, MPS):** development, tests, the fast simulator and its training runs.
- **HPC cluster (Slurm):** dataset packing and human-data pretraining.
- **Rented GPU box (short sessions):** live CS2 clients for evaluation and DAgger; provisioned by `scripts/provision_vast_fleet.sh` and destroyed when idle.

On Apple Silicon MPS (PyTorch 2.15), always set both watermarks together so oversize allocations fail fast rather than wiring unified memory:

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15 uv run python scripts/verify_data.py
```

## Offline stages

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

## Data licence

CounterStrike-Dataset is CC BY-NC 4.0 (non-commercial research); Valve retains rights to the game assets.

## References

- Project page: https://arnieramesh.com/counterstrike/
- Paper: https://arnieramesh.com/counterstrike/paper/counterstrike-25k.pdf
- Upstream dataset pipeline: https://github.com/AnirudhhRamesh/CounterStrike-Dataset
- Hugging Face dataset: https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset
