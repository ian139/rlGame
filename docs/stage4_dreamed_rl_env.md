# Stage 4: Plug-and-Play Dreamed RL Sandbox (`cs2rl.env`)

This document specifies the design, interfaces, evaluation protocol, and staged delivery plan for turning the trained `cs2rl` stack into a standalone, parameterized CS2 RL environment. External developers can plug in their own bots, train them inside the neural world model without launching the CS2 game client, and compare them on a standardized leaderboard.

## 1. End-to-End Pipeline & Ownership

| Stage | Scope | Depends On | Status |
|---|---|---|---|
| **0. Data Backbone** | Cross-platform HF reader, DuckDB scenario miner, 10-POV alignment, H.264/NPZ packer | — | Done |
| **1. Privileged Critic** | 16 Hz 10-player `(V, Q)` `SetIQLCritic` + 4-slice offline eval | Stage 0 | Done |
| **1.5. Replay Viewer** | Local HTTP viewer with 2D radar, 3D map, critic curves, pluggable `OverlayProvider` & `RolloutProvider` | Stage 1 | Done (UI polish ongoing) |
| **2. Visual Action Policy** | 16 Hz visual-only `VisualActionPolicy` (`DINOv2-S` / `ViT-S`) + clipped AWR + BC anchor | Stage 1 advantages | Code done; 2b training queued |
| **3. Multi-View World Model** | 8 Hz `256x144` `FactDiT-57M` + Diffusion Forcing + Plucker rays + `TelemetryHead` | Stage 0 | Code done; 3b data packing |
| **3c. Take-Over Sandbox** | `FactDiTWorldModel` wired into viewer's `RolloutProvider` (`/api/rollout/branch`) for interactive branching + Stage 2 bot `OverlayProvider` | Stage 3b (+ Stage 2b) | Planned |
| **4. Dreamed RL Sandbox** | Gym-style `reset()`/`step(action)` API, configurable scenarios & rewards, vectorized GPU stepping, anti-exploit benchmark, and hosted service | Stage 3b + Stage 1 (+ Stage 2b opponents) | **Planned (this doc)** |

Stages 3c and 4 share the same `FactDiTWorldEngine` stepping core. Any speedups (fewer denoising steps, KV caching, `torch.compile`, or camera/Plucker propagation fixes) apply to both the interactive viewer and headless RL training.

## 2. System Architecture

```text
Scenario Config (map pool, round phase, economy, ego slot, seed)
        │
        ▼
ScenarioSampler ──► initial context window (T_ctx=8 clean latents, cameras, telemetry)
        │
        ▼
┌────────────────────────────────────────────────────────────────────────┐
│                       DreamedCS2Env (Gym API)                          │
│                                                                        │
│  step(action) @ 8 Hz                                                   │
│    1. Action adapter: discrete (ActionSpace) or continuous (dp, dy)    │
│    2. Non-ego controllers: replay / Stage 2 bot / scripted / noop      │
│    3. Camera updater: integrate (dp, dy) & telemetry pos -> Plucker    │
│    4. FactDiTWorldEngine: denoise next latent frame + TelemetryHead    │
│    5. Optional VAE decode -> 256x144 RGB frame                         │
│    6. RewardComputer: telemetry deltas + optional Stage 1 critic ΔV    │
│    7. Guardrails: death, round end, max_episode_steps, drift cutoff    │
│    8. Return (obs, reward, terminated, truncated, info)                │
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼
BotPolicy (User RL agent | Stage2PolicyBot | RandomBot | NoopBot)
```

## 3. Planned Package Layout

No code is built yet; when Stage 4a starts, the implementation will live in isolated modules so it does not disturb Stages 1–3:

- `src/cs2rl/env/__init__.py` — public SDK exports (`DreamedCS2Env`, `DreamedEnvConfig`, `BotPolicy`, `evaluate_bot`).
- `src/cs2rl/env/config.py` — typed dataclasses (`DreamedEnvConfig`, `ScenarioConfig`, `EngineConfig`, `ObservationConfig`, `ActionConfig`, `RewardConfig`) with YAML loading and validation.
- `src/cs2rl/env/spaces.py` — Gym-compatible space definitions (`Box`, `Dict`, `Discrete`, `MultiBinary`) and action translators between Stage 2's discrete `ActionSpace` (`65x65` mu-law pitch/yaw + 12 buttons + 44 weapons) and Stage 3's continuous `(delta_pitch, delta_yaw, buttons, weapon_class)`.
- `src/cs2rl/env/sampler.py` — `ScenarioSampler` that loads initial `T_ctx` frames from Stage 3 `.pt` latent shards + Parquet metadata, supporting filters for map, round phase (early/mid/clutch/post-plant), alive count, economy tier, and co-visibility.
- `src/cs2rl/env/engine.py` — `WorldEngine` protocol with:
  - `MockWorldEngine`: deterministic CPU kinematics/latent stub for unit tests and fast bot smoke checks.
  - `FactDiTWorldEngine`: real Stage 3b `FactDiTWorldModel` + VAE (`madebyollin/sdxl-vae-fp16-fix`) stepping engine using sliding `causal_window` Diffusion Forcing denoising, camera/Plucker ray updates, and `decode_telemetry()`.
- `src/cs2rl/env/reward.py` — `RewardComputer` returning scalar reward plus per-term diagnostics in `info["reward_terms"]`.
- `src/cs2rl/env/dreamed_env.py` — `DreamedCS2Env`, `VectorizedDreamedCS2Env`, `BotPolicy` protocol, built-in baselines (`NoopBot`, `RandomBot`, `ReplayBot`, `Stage2PolicyBot`), and `evaluate_bot()`.
- `configs/env_sandbox.yaml` — default plug-and-play environment config.
- `scripts/run_env_benchmark.py` — CLI to evaluate any `module:factory` bot on the fixed scenario suite and emit a JSON + Markdown report.
- `tests/test_dreamed_env.py` — unit tests for both `MockWorldEngine` and a tiny `FactDiTWorldModel` + `MockImageVAE`.

## 4. Environment Contract

### 4.1 Observations
Configurable via `observation.mode`:
- **`rgb`**: `(H, W, 3)` `uint8` ego POV frame (`144x256` default, decoded from VAE latents). Matches visual-only bot training.
- **`latent`**: `(4, 18, 32)` `float32` raw SDXL VAE latent. Skips VAE decoding for much higher RL throughput.
- **`rgb+telemetry`**: dictionary containing `rgb`, `latent`, and predicted telemetry from `FactDiTWorldModel.telemetry_head` (`alive`, `player_positions`, `player_hp`, `bomb_planted`, `bomb_coords`, plus `step`, `ego_slot`, `map_name`).

### 4.2 Actions
Configurable via `action.mode`:
- **`discrete`** (default, matches Stage 2 `ActionSpace`):
  - `pitch_bin`: `int` in `[0, 64]` (mu-law `max=30 deg, mu=40`)
  - `yaw_bin`: `int` in `[0, 64]` (mu-law `max=90 deg, mu=80`)
  - `buttons`: `12`-element binary vector (`forward, back, left, right, jump, duck, walk, fire, rightclick, reload, inspect, use`)
  - `weapon_class`: `int` in `[0, 43]` (`CANONICAL_WEAPON_IDS` + other)
- **`continuous`** (matches Stage 3 `FactDiTWorldModel` directly):
  - `delta_pitch`: `float` in `[-30.0, 30.0]` deg
  - `delta_yaw`: `float` in `[-90.0, 90.0]` deg
  - `buttons`: `12`-element binary vector
  - `weapon_class`: `int` in `[0, 43]`

### 4.3 Non-Ego Players (Teammates & Opponents)
When `num_views > 1` (e.g., 4-POV synced world model):
- **`replay`**: non-ego slots execute recorded match actions (fast, realistic background motion, breaks down after major trajectory divergence).
- **`policy`**: non-ego slots run a frozen Stage 2 `VisualActionPolicy` checkpoint (true reactive opponents/teammates).
- **`noop` / `random`**: diagnostic modes for unit testing and ablation.

### 4.4 Reward Specification
`RewardComputer` computes a weighted sum and logs every term in `info["reward_terms"]`:
- `damage_dealt`: positive weight per point of enemy HP lost (`+0.01 * delta_enemy_hp`).
- `damage_taken`: negative weight per point of ego HP lost (`-0.01 * delta_ego_hp`).
- `kill`: sparse bonus per enemy transitioning `alive: True -> False` (`+1.0`).
- `death`: sparse penalty when ego transitions `alive: True -> False` (`-1.0`).
- `bomb_event`: sparse bonus/penalty on `bomb_planted` transitions aligned with ego team (`+0.5`).
- `survival_step`: small per-step alive shaping (`+0.002`).
- `critic_potential` (optional): potential-based shaping `w * (gamma * V_ego(s_{t+1}) - V_ego(s_t))` using the Stage 1 `SetIQLCritic` evaluated on reconstructed state telemetry.

### 4.5 Termination & Drift Guardrails
Neural world models drift over long rollouts. Episodes end cleanly under two distinct flags (standard Gymnasium semantics):
- **`terminated = True`**: ego dies, all enemies eliminated, or round objective resolves.
- **`objective_completed`** (episode summary): set by the terminating event (bomb exploded → T, defused → CT, enemies eliminated → ego, `round_over` winner). An episode that reaches `max_episode_steps` without terminating counts as completed only for a T-side ego whose bomb is still planted.
- **`truncated = True`**:
  - `step >= max_episode_steps` (configurable up to `160` steps = `20 s` at 8 Hz; supports horizon curriculum starting at `40–80` steps and scaling to `120–160` steps).
  - Latent divergence cutoff: `rms(latent) > max_latent_norm` or non-finite tensor detected.

To keep 15–20 s rollouts coherent beyond the 4 s (`32`-frame) Stage 3 training window, `FactDiTWorldEngine` supports two inference-time stabilization controls:
- **Anchor-frame pinning (`anchor_frames`, default `1–2`):** Keeps the initial ground-truth context frame(s) pinned at the front of `causal_window` while sliding the remaining frames, preserving map lighting, HUD, and geometry anchors.
- **History noise stabilization (`rollout_context_noise`, default `0.05–0.10`):** Applies small Diffusion Forcing noise to previously generated history frames so the denoiser corrects compounding drift instead of treating slightly degraded frames as clean ground truth.

### 4.6 Planned Default Config (`configs/env_sandbox.yaml`)

```yaml
scenario:
  maps: [de_dust2, de_mirage, de_inferno, de_nuke, de_ancient, de_anubis, de_overpass, de_cache]  # the 8 maps in 1k_train/val/test
  ego_slot: 0
  ego_team: "CT"
  num_views: 1                  # 1 for fast single-POV RL; 4 for synced multi-POV
  context_frames: 8             # 1.0 s clean context @ 8 Hz
  max_episode_steps: 160        # Up to 20.0 s rollout cap @ 8 Hz (40/80/120/160 curriculum)
  step_hz: 8
  shards_dir: null              # Directory of Stage 3 .pt latent shards

engine:
  backend: "factdit"            # "mock" | "factdit"
  world_checkpoint: null        # Path to Stage 3b FactDiTWorldModel checkpoint
  world_config: "configs/world_model.yaml"
  vae_backend: "diffusers"      # "mock" | "diffusers"
  vae_model_id: "madebyollin/sdxl-vae-fp16-fix"
  device: "cuda"
  num_denoise_steps: 8          # Tune 4-16 for throughput vs fidelity
  causal_window: 32
  anchor_frames: 2              # Pin initial GT context frames while sliding the rest
  rollout_context_noise: 0.05   # Small Diffusion Forcing noise on history frames to curb drift
  decode_rgb: true
  max_latent_norm: 50.0

observation:
  mode: "rgb+telemetry"         # "rgb" | "latent" | "rgb+telemetry"
  image_height: 144
  image_width: 256

action:
  mode: "discrete"              # "discrete" | "continuous"
  opponent_controller: "policy" # "noop" | "random" | "replay" | "policy"

reward:
  damage_dealt_weight: 0.01
  damage_taken_weight: -0.01
  kill_reward: 1.0
  death_penalty: -1.0
  bomb_plant_reward: 0.5
  survival_step_reward: 0.002
  critic_shaping_weight: 0.0
  critic_gamma: 0.994
```

### 4.7 Plug-and-Play Bot Interface

External users implement a minimal two-method interface:

```python
class BotPolicy(Protocol):
    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None: ...
    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]: ...
```

## 5. Anti-Exploit Evaluation & Leaderboard Design

A bot trained inside a neural world model can learn adversarial inputs that exploit world-model flaws (for example, rapid camera shakes that cause the telemetry head to hallucinate enemy deaths). Ranking bots on dreamed-env reward alone is therefore unreliable.

The Stage 4 benchmark pairs two independent scores on a fixed, versioned held-out scenario suite (covering all 8 maps across duel, clutch, retake, and eco slices):

1. **Closed-Loop Dreamed Score**: episode return, kill/death ratio, damage delta, objective completion, and drift-free survival length inside `DreamedCS2Env` against frozen Stage 2b opponents.
2. **Offline Ground-Truth Anchor**: held-out replay evaluation using the Stage 1 `SetIQLCritic` advantage (`A_ego`) and Stage 2 4-slice action metrics (`eval_policy.py`) on real human frames.

Leaderboard eligibility requires passing both a minimum offline anchor bar (preventing degenerate out-of-distribution policies) and a latent-drift sanity check (flagging policies whose actions trigger abnormal latent norms or high truncation rates).

## 6. Sub-Stage Execution Plan

### Stage 4a: Core SDK & Mock Engine (Can start anytime; no training dependency)
- Implement `src/cs2rl/env/` (`config.py`, `spaces.py`, `engine.py`, `reward.py`, `dreamed_env.py`), `configs/env_sandbox.yaml`, `scripts/run_env_benchmark.py`, and `tests/test_dreamed_env.py`.
- Verify end-to-end on CPU with `MockWorldEngine` and a tiny `FactDiTWorldModel` + `MockImageVAE`.
- **Exit bar:** All unit tests pass; custom bots can be plugged in and evaluated via CLI.

### Stage 4b: Stage 3b + Stage 2b Integration & Drift Calibration (After 3b and 2b checkpoints finish)
- Wire real Stage 3b `FactDiTWorldModel` checkpoints and `madebyollin/sdxl-vae-fp16-fix` into `FactDiTWorldEngine`.
- Implement `ScenarioSampler` over packed Stage 3 `.pt` shards and Parquet metadata.
- Wire Stage 2b `VisualActionPolicy` into `Stage2PolicyBot` as both a baseline submission and the default opponent controller.
- Measure rollout fidelity at 5 s / 10 s / 15 s / 20 s (40 / 80 / 120 / 160 steps @ 8 Hz) and calibrate `num_denoise_steps` (4–16), `anchor_frames`, `rollout_context_noise`, and `max_latent_norm`. If 15–20 s coherence degrades sharply beyond the 32-frame window, run a short Stage 3b fine-tune at `window_frames: 64` (8 s).
- Also wire `FactDiTWorldEngine` into Stage 1.5 viewer's `RolloutProvider` (completing Stage 3c).
- **Exit bar:** Stable closed-loop rollouts up to 20 s on real checkpoints with calibrated drift guardrails and visual inspection via the viewer.

### Stage 4c: Vectorized GPU Stepping & Dual-Score Benchmark
- Add batched `VectorizedDreamedCS2Env` running `B` parallel episodes on a single GPU, with configurable horizon curriculum (train on 5–10 s scenarios first, then extend to 15–20 s).
- Profile and optimize inference latency (bf16 autocast, `torch.compile`, KV-cached causal temporal attention, optional latent-only observation mode skipping VAE decode).
- Freeze the versioned held-out scenario suite and dual-score leaderboard evaluator.
- **Exit bar:** Measured GPU steps/sec supports online RL fine-tuning (PPO/GRPO/AWR); single CLI produces reproducible dual-score leaderboard reports.

### Stage 4d: Hosted Multi-Tenant Sandbox Service
- Expose `VectorizedDreamedCS2Env` behind a GPU worker API (HTTP/WebSocket or gRPC) with per-user session limits, episode timeouts, and container-isolated bot execution.
- Export dreamed episode trajectories directly into the Stage 1.5 viewer format so users can inspect their bot's runs in 2D radar, 3D map, and POV video.
- **Exit bar:** External users can submit a bot, run against the hosted scenario suite, inspect replays, and appear on the leaderboard.
