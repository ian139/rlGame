"""Cycle 4: Eyes-Combat-RL (100% Pixel Enemy Detection + Learned Aim/Spray/Strafe/Fire Residual).

Architecture:
- Eyes: Frozen `gate_mix_s0` DINOv2-S running on raw 3D Metal 448x252 POV pixels.
  Produces pixel-only `(peak_score, det_yaw_deg, det_pitch_deg, log_dist, height)`
  with ZERO ground-truth enemy coordinates and ZERO `los_mask`.
- Legal Static-Map Movement (when no enemy is detected in pixels):
  Routes cleanly along static Dust II geometry (A Site, B Site, Mid, planted bomb)
  so the agent never gets wedged on doorframes (`los=0` timeouts eliminated).
- Learned Neural Combat Policy (trained with Active-Opponent Online PPO on MPS):
  Takes `[det_feats (15), self_hud (28), prev_act (9)]` through a 128-d GRU + MLP
  and outputs:
    * Residual aim correction `(res_yaw, res_pitch)` added to pixel-derived
      `(det_yaw_deg - 2*punch_yaw, det_pitch_deg - 2*punch_pitch)` for headshot & AK/M4 spray mastery
    * Learned combat buttons (`fire`, `duck`, `strafe_left`, `strafe_right`, `counter_strafe`)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from cs2rl.data.schema import BUTTON_INDEX, NUM_BUTTONS
from cs2rl.sim.env import GF, PF, TEAM_NAME, FastSimConfig, FastSimVecEnv
from cs2rl.sim.nav import get_navigator
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_action_arrays
from cs2rl.strikebench.agents import AgentResponse, TacticalAgent, TokenUsage, create_agent
from cs2rl.strikebench.eyes_policy import (
    DET_FEAT_DIM,
    SELF_HUD_DIM,
    SPATIAL_H,
    SPATIAL_W,
    FrozenEyesEncoder,
    extract_legal_self_hud_batch,
    extract_legal_self_hud_single,
)
from cs2rl.strikebench.metal_renderer import MetalPOVRenderer, MetalRendererConfig
from cs2rl.strikebench.observer import LegalBriefing
from cs2rl.strikebench.orders import TacticalOrder
from cs2rl.strikebench.perception_probe import DEFAULT_GATE_MIX_CKPT
from cs2rl.strikebench.runner import run_round
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios

_FIRE = BUTTON_INDEX["fire"]
_FWD = BUTTON_INDEX["forward"]
_BACK = BUTTON_INDEX["back"]
_LEFT = BUTTON_INDEX["left"]
_RIGHT = BUTTON_INDEX["right"]
_DUCK = BUTTON_INDEX["duck"]
_USE = BUTTON_INDEX["use"]

_DET_THRESH = 0.25


class CombatResidualPolicy(nn.Module):
    """Neural residual aim, AK/M4 spray, counter-strafe, crouch & fire policy."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        in_dim = DET_FEAT_DIM + SELF_HUD_DIM  # 15 + 28 = 43
        self.enc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        # Residual aim offset in degrees (tanh * [6.0, 5.0]) + 4 combat controls: [fire, duck, strafe_l, strafe_r]
        self.res_aim = nn.Linear(hidden_dim, 2)
        self.res_log_std = nn.Parameter(torch.tensor([-1.8, -1.8], dtype=torch.float32))
        self.combat_logits = nn.Linear(hidden_dim, 4)
        self.value_head = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.res_aim.weight, gain=0.05)
        nn.init.zeros_(self.res_aim.bias)
        nn.init.orthogonal_(self.combat_logits.weight, gain=0.1)
        # Mild prior: encourage fire when enemy is detected, discourage spam duck/strafe initially
        self.combat_logits.bias.data.copy_(torch.tensor([0.8, -1.0, -1.2, -1.2]))
        nn.init.orthogonal_(self.value_head.weight, gain=0.1)
        nn.init.zeros_(self.value_head.bias)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

    def forward(
        self,
        det_feats: torch.Tensor,
        self_hud: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        single = det_feats.ndim == 2
        if single:
            det_feats = det_feats.unsqueeze(1)
            self_hud = self_hud.unsqueeze(1)
        x = self.enc(torch.cat([det_feats, self_hud], dim=-1))
        if hidden is None:
            hidden = self.init_hidden(x.shape[0], x.device)
        out_h, next_h = self.gru(x, hidden)
        aim_mean = torch.tanh(self.res_aim(out_h))
        aim_std = torch.exp(self.res_log_std.clamp(-3.2, 0.0)).view(1, 1, 2).expand_as(aim_mean)
        c_logits = self.combat_logits(out_h)
        val = self.value_head(out_h).squeeze(-1)
        if single:
            aim_mean, aim_std, c_logits, val = aim_mean.squeeze(1), aim_std.squeeze(1), c_logits.squeeze(1), val.squeeze(1)
        return {"aim_mean": aim_mean, "aim_std": aim_std, "c_logits": c_logits, "value": val, "hidden": next_h}


def compute_hybrid_action_single(
    env: FastSimVecEnv,
    b: int,
    slot: int,
    det_np: np.ndarray,
    hud_np: np.ndarray,
    res_aim: np.ndarray,
    c_btns: np.ndarray,
    *,
    suppress_combat: bool = False,
    damage_turn: bool = False,
) -> tuple[float, float, np.ndarray]:
    """Combine 100% legal static-map patrol with 100% pixel-driven neural combat."""
    btns = np.zeros(NUM_BUTTONS, dtype=np.float32)
    r = env.players[b, slot]
    my_team = int(r[PF["team"]])
    # Legal top-HUD scoreboard count: number of enemies still alive (never shoot dead bodies post-kill!)
    n_pl = int(env.globals[b, GF["num_players"]])
    enemies_alive = sum(
        1 for s in range(n_pl)
        if int(env.players[b, s, PF["team"]]) != my_team and float(env.players[b, s, PF["alive"]]) > 0.5
    )
    peak_sc = float(det_np[0])
    det_yaw = float(det_np[1]) * 30.0  # pixel-derived yaw offset deg
    det_pitch = float(det_np[2]) * 15.0  # pixel-derived pitch offset deg

    if not suppress_combat and enemies_alive > 0 and peak_sc >= _DET_THRESH:
        # 100% PIXEL-DRIVEN COMBAT (zero enemy coords, zero los_mask!)
        punch_p = float(r[PF["punch_pitch"]])
        punch_y = float(r[PF["punch_yaw"]])
        # Residual aim refines headshot elevation & AK/M4 spray control
        dy = float(np.clip(det_yaw - 2.0 * punch_y + float(res_aim[0]) * 6.0, -25.0, 25.0))
        dp = float(np.clip(det_pitch - 2.0 * punch_p + float(res_aim[1]) * 5.0, -12.0, 12.0))

        # Counter-strafe to stop cleanly before firing
        fwd_v = float(hud_np[0]) * 250.0
        left_v = float(hud_np[1]) * 250.0
        spd = float(hud_np[2]) * 250.0
        if spd > 55.0:
            if fwd_v > 20.0:
                btns[_BACK] = 1.0
            elif fwd_v < -20.0:
                btns[_FWD] = 1.0
            if left_v > 20.0:
                btns[_RIGHT] = 1.0
            elif left_v < -20.0:
                btns[_LEFT] = 1.0
        else:
            if float(c_btns[2]) >= 0.5:
                btns[_LEFT] = 1.0
            elif float(c_btns[3]) >= 0.5:
                btns[_RIGHT] = 1.0

        if float(c_btns[1]) >= 0.5:
            btns[_DUCK] = 1.0

        aim_err = math.hypot(det_yaw, det_pitch)
        shots_now = float(r[PF["shots_fired"]])
        inacc_now = float(r[PF["inaccuracy"]])
        burst_ok = (shots_now < 5.0) or (inacc_now < 0.045)
        if (
            float(c_btns[0]) >= 0.5
            and spd <= 65.0
            and aim_err <= 4.5
            and burst_ok
            and float(r[PF["reloading"]]) < 0.5
        ):
            btns[_FIRE] = 1.0
        return dp, dy, btns

    # Legal damage-taken reflex: if shot from outside FOV, spin to scan for attacker
    if damage_turn and enemies_alive > 0:
        return 0.0, 25.0, btns

    # NO ENEMY IN PIXELS: 100% legal static-map Dust II objective movement + bomb plant/defuse
    ready = np.zeros(env.num_envs, dtype=np.uint8)
    env.core.slot_bomb_ready(ready, slot)
    if ready[b] > 0:
        btns[_USE] = 1.0
        return 0.0, 0.0, btns

    wp_f = float(hud_np[24])
    wp_l = float(hud_np[25])
    lk_err_deg = float(hud_np[26]) * 90.0
    stuck = float(hud_np[27]) > 0.5

    dy = float(np.clip(lk_err_deg * 0.45, -18.0, 18.0))
    dp = float(np.clip(-float(r[PF["pitch"]]) * 0.4, -8.0, 8.0))

    if wp_f > 0.35:
        btns[_FWD] = 1.0
    elif wp_f < -0.35:
        btns[_BACK] = 1.0
    if wp_l > 0.35:
        btns[_LEFT] = 1.0
    elif wp_l < -0.35:
        btns[_RIGHT] = 1.0
    if stuck and btns[_FWD] == 0.0 and btns[_BACK] == 0.0:
        btns[_FWD] = 1.0
        btns[_LEFT if (int(env.globals[b, GF["step"]]) // 16) % 2 == 0 else _RIGHT] = 1.0
    return dp, dy, btns


class EyesCombatAgent(TacticalAgent):
    """StrikeBench 2 direct-pixel agent using `gate_mix_s0` Eyes + PPO CombatResidualPolicy."""

    is_direct_pixel_agent: bool = True
    wants_self_hud: bool = True
    wants_env_for_pixels: bool = True

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        eyes_encoder: FrozenEyesEncoder | None = None,
        name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name or f"eyes_combat:{self.checkpoint_path.stem}"
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        ck = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.eyes = (
            eyes_encoder
            if eyes_encoder is not None
            else FrozenEyesEncoder(ck.get("eyes_ckpt") or DEFAULT_GATE_MIX_CKPT).to(self.device).eval()
        )
        self.policy = CombatResidualPolicy(hidden_dim=int(ck.get("hidden_dim", 128))).to(self.device).eval()
        self.policy.load_state_dict(ck["policy"], strict=True)
        self._hidden: dict[int, torch.Tensor] = {}
        self._env_ref: FastSimVecEnv | None = None
        self._fire_streak: dict[int, int] = {}
        self._suppress_until: dict[int, int] = {}
        self._prev_hp: dict[int, float] = {}
        self._dmg_turn_until: dict[int, int] = {}

    def reset_round(self) -> None:
        self._hidden.clear()
        self._fire_streak.clear()
        self._suppress_until.clear()
        self._prev_hp.clear()
        self._dmg_turn_until.clear()

    def decide(self, briefing: LegalBriefing, trigger_reasons: tuple[str, ...], *, pov_rgb: Any | None = None) -> AgentResponse:
        return AgentResponse(
            order=TacticalOrder(verb="hold_angle", callout=briefing.self_state.callout),
            usage=TokenUsage(),
            latency_ms=0.0,
            raw_text="EyesCombatRL pixel policy",
        )

    @torch.no_grad()
    def act_from_pixels_with_env(
        self,
        env: FastSimVecEnv,
        b: int,
        slot: int,
        rgb_hwc: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        if rgb_hwc.shape[0] != self.eyes.img_height or rgb_hwc.shape[1] != self.eyes.img_width:
            im = Image.fromarray(rgb_hwc, mode="RGB").resize((self.eyes.img_width, self.eyes.img_height), Image.BILINEAR)
            rgb_hwc = np.asarray(im, dtype=np.uint8)
        x = torch.from_numpy(rgb_hwc).permute(2, 0, 1).unsqueeze(0).to(self.device)
        det, _ = self.eyes.extract(x, spatial_hw=(SPATIAL_H, SPATIAL_W))
        hud_np = extract_legal_self_hud_single(env, b, slot)
        hud_t = torch.from_numpy(hud_np).unsqueeze(0).to(self.device)
        h = self._hidden.get(slot)
        if h is None:
            h = self.policy.init_hidden(1, self.device)
        out = self.policy(det, hud_t, h)
        self._hidden[slot] = out["hidden"]
        res_aim = out["aim_mean"][0].cpu().numpy()
        c_btns = (torch.sigmoid(out["c_logits"][0]) >= 0.5).float().cpu().numpy()
        step_now = int(env.globals[b, GF["step"]])
        hp_now = float(env.players[b, slot, PF["health"]])
        prev_hp = self._prev_hp.get(slot, hp_now)
        self._prev_hp[slot] = hp_now
        if hp_now < prev_hp - 0.5:
            self._dmg_turn_until[slot] = step_now + 7
        suppress = step_now < self._suppress_until.get(slot, -1)
        dmg_turn = step_now < self._dmg_turn_until.get(slot, -1)
        dp, dy, btns = compute_hybrid_action_single(
            env, b, slot, det[0].cpu().numpy(), hud_np, res_aim, c_btns,
            suppress_combat=suppress, damage_turn=dmg_turn,
        )
        # Anti-wall-shoot guard (100% legal, uses only own fire button + step counter):
        # if firing >= 18 consecutive steps without a kill, briefly advance past false-positive wall shadows.
        if btns[_FIRE] > 0.5:
            st = self._fire_streak.get(slot, 0) + 1
            self._fire_streak[slot] = st
            if st >= 18:
                self._fire_streak[slot] = 0
                self._suppress_until[slot] = step_now + 24
        else:
            self._fire_streak[slot] = 0
        return dp, dy, btns


def _eval_combat_agent(
    ckpt_path: Path,
    eyes: FrozenEyesEncoder,
    renderer: MetalPOVRenderer,
    *,
    opponents: tuple[str, ...] = ("scripted_default", "aggressive"),
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, tuple[float, float]]:
    """Evaluate `EyesCombatAgent` in real StrikeBench 2 1v1 cover duels."""
    from cs2rl.strikebench.controller import TacticalActionExecutor, TacticalTriggerTracker, TeamRadioBus
    from cs2rl.strikebench.observer import serialize_legal_briefing

    ag = EyesCombatAgent(ckpt_path, eyes_encoder=eyes)
    scenarios = resolve_strikebench_scenarios(["sb_1v1_a_long", "sb_1v1_mid", "sb_1v1_b_site"])
    nav = get_navigator()
    results: dict[str, tuple[float, float]] = {}

    for opp_name in opponents:
        opp = create_agent(opp_name)
        wins = 0
        total = 0
        dmgs: list[float] = []
        for sc in scenarios:
            for seed in seeds:
                for side in ("T", "CT"):
                    env = FastSimVecEnv(
                        FastSimConfig(
                            num_envs=1, scenarios=(sc,), seed=seed, obs_mode="legal",
                            terminate_on_ego_death=False, auto_reset=False,
                            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "route_cache"): 1.0},
                        )
                    )
                    ordered = env._slot_order(sc)
                    t_slots = [k for k, sp in enumerate(ordered) if sp.team == "T"]
                    ct_slots = [k for k, sp in enumerate(ordered) if sp.team == "CT"]
                    env.core.set_scenario_bomb([t_slots[0]], [1 << ct_slots[0]])
                    env.set_controlled_slots([0, 1])
                    env.reset(seed=seed)
                    ag.reset_round()
                    opp.reset_round()

                    slot_teams = [TEAM_NAME[int(env.players[0, s, PF["team"]])] for s in range(2)]
                    pnames = ["T1" if slot_teams[0] == "T" else "CT1", "T1" if slot_teams[1] == "T" else "CT1"]
                    cand_slot = 0 if slot_teams[0] == side else 1
                    opp_slot = 1 - cand_slot

                    ex = TacticalActionExecutor(env, nav=nav)
                    tr = TacticalTriggerTracker(2)
                    radio = TeamRadioBus()
                    opp_order = None
                    dp = np.zeros((1, env.max_players), dtype=np.float32)
                    dy = np.zeros((1, env.max_players), dtype=np.float32)
                    btns = np.zeros((1, env.max_players, NUM_BUTTONS), dtype=np.float32)
                    dmg_dealt = dmg_taken = 0.0

                    for _ in range(sc.max_steps + 700):
                        if bool(env.terminated[0]) or bool(env.truncated[0]):
                            break
                        povs = renderer.render_fastsim_povs(env, 0, [cand_slot], buttons_all=btns[0])
                        dp.fill(0.0); dy.fill(0.0); btns.fill(0.0)
                        if env.players[0, cand_slot, PF["alive"]] > 0.5:
                            p_c, y_c, b_c = ag.act_from_pixels_with_env(env, 0, cand_slot, povs[cand_slot])
                            dp[0, cand_slot], dy[0, cand_slot], btns[0, cand_slot] = p_c, y_c, b_c
                        if env.players[0, opp_slot, PF["alive"]] > 0.5:
                            brief = serialize_legal_briefing(env, 0, opp_slot, player_names=pnames, team_radio=(), current_order=opp_order)
                            reasons = tr.check(opp_slot, brief, opp_order, 0, None)
                            if reasons:
                                opp_order = opp.decide(brief, reasons).order
                                tr.on_new_order(opp_slot)
                            if opp_order is not None:
                                p_o, y_o, b_o = ex.compute_slot_action(0, opp_slot, opp_order)
                                dp[0, opp_slot], dy[0, opp_slot], btns[0, opp_slot] = p_o, y_o, b_o
                        env.step({"delta_pitch": dp, "delta_yaw": dy, "buttons": btns})
                        for ev in env.events_as_dicts(0):
                            if ev["event"] == "player_hurt":
                                d = float(ev.get("dmg_health", 0))
                                at = TEAM_NAME.get(int(ev.get("attacker_team", 0)), "")
                                vt = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                                if at == side and vt != side:
                                    dmg_dealt += d
                                elif vt == side and at != side:
                                    dmg_taken += d
                    w = TEAM_NAME.get(int(env.globals[0, GF["winner"]]), "")
                    if not w and bool(env.truncated[0]):
                        w = "CT"
                    wins += int(w == side)
                    total += 1
                    dmgs.append(dmg_dealt - dmg_taken)
        results[opp_name] = (wins / max(total, 1), float(np.mean(dmgs)) if dmgs else 0.0)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Cycle 4: EyesCombatRL Active-Opponent PPO")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--out-dir", type=str, default="outputs/eyes_rl_v5")
    args = ap.parse_args()

    from scripts.hillclimb_eyes_rl import _opponent_active_actions, build_cover_1v1_scenarios

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "hillclimb_log.json"
    log_records: list[dict[str, Any]] = []

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    eyes = FrozenEyesEncoder(DEFAULT_GATE_MIX_CKPT).to(device).eval()
    policy = CombatResidualPolicy(hidden_dim=128).to(device)
    renderer = MetalPOVRenderer(
        MetalRendererConfig(width=eyes.img_width, height=eyes.img_height, max_views=max(16, args.num_envs), shadows=True)
    )

    # Save and evaluate zero-shot baseline (before any PPO updates!)
    init_path = out_dir / "combat_init.pt"
    torch.save({"policy": policy.state_dict(), "eyes_ckpt": eyes.ckpt_path, "hidden_dim": 128}, init_path)
    ev0 = _eval_combat_agent(init_path, eyes, renderer, opponents=("scripted_default", "aggressive"), seeds=(0, 1))
    print(
        f"[Init 0/{args.updates}] vs_scripted={ev0['scripted_default'][0]*100:5.1f}% ({ev0['scripted_default'][1]:+5.1f}) "
        f"vs_aggr={ev0['aggressive'][0]*100:5.1f}% ({ev0['aggressive'][1]:+5.1f})",
        flush=True,
    )

    scenarios = build_cover_1v1_scenarios()
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=args.num_envs, scenarios=scenarios, seed=42, obs_mode="legal",
            terminate_on_ego_death=False, auto_reset=True,
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "route_cache"): 1.0},
        )
    )
    env.set_controlled_slots([0, 1])
    env.reset(seed=42)
    nav = get_navigator()
    opp_cfg = ScriptedTeacherConfig(version=5, counter_strafe=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-4)

    hidden = policy.init_hidden(args.num_envs, device)
    ego_slots = [0] * args.num_envs
    dp_all = np.zeros((args.num_envs, env.max_players), dtype=np.float32)
    dy_all = np.zeros((args.num_envs, env.max_players), dtype=np.float32)
    btns_all = np.zeros((args.num_envs, env.max_players, NUM_BUTTONS), dtype=np.float32)

    best_score = (0.5 * (ev0["scripted_default"][0] + ev0["aggressive"][0]), 0.5 * (ev0["scripted_default"][1] + ev0["aggressive"][1]))
    best_path = out_dir / "combat_best.pt"
    torch.save({"policy": policy.state_dict(), "eyes_ckpt": eyes.ckpt_path, "hidden_dim": 128, "eval": ev0}, best_path)

    rollout_len = 128
    gamma, lam, clip_eps = 0.99, 0.95, 0.2
    t0 = time.perf_counter()
    total_steps = 0

    try:
        for upd in range(args.updates):
            policy.eval()
            b_det = torch.empty((args.num_envs, rollout_len, DET_FEAT_DIM), dtype=torch.float32)
            b_hud = torch.empty((args.num_envs, rollout_len, SELF_HUD_DIM), dtype=torch.float32)
            b_aim = torch.empty((args.num_envs, rollout_len, 2), dtype=torch.float32)
            b_cb = torch.empty((args.num_envs, rollout_len, 4), dtype=torch.float32)
            b_lp = torch.empty((args.num_envs, rollout_len), dtype=torch.float32)
            b_val = torch.empty((args.num_envs, rollout_len), dtype=torch.float32)
            b_rew = torch.empty((args.num_envs, rollout_len), dtype=torch.float32)
            b_done = torch.empty((args.num_envs, rollout_len), dtype=torch.float32)
            init_h = hidden.detach().cpu().clone()
            ep_k = ep_d = 0

            for t in range(rollout_len):
                rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
                hud_np = extract_legal_self_hud_batch(env, slot=0)
                x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device)
                hud_t = torch.from_numpy(hud_np).to(device)
                with torch.no_grad():
                    det, _ = eyes.extract(x, spatial_hw=(SPATIAL_H, SPATIAL_W))
                    out = policy(det, hud_t, hidden)
                    ad = torch.distributions.Normal(out["aim_mean"], out["aim_std"])
                    cd = torch.distributions.Bernoulli(logits=out["c_logits"])
                    aim_s = ad.sample().clamp(-1.0, 1.0)
                    cb_s = cd.sample()
                    lp = ad.log_prob(aim_s).sum(dim=-1) + cd.log_prob(cb_s).sum(dim=-1)

                det_np = det.cpu().numpy()
                aim_np = aim_s.cpu().numpy()
                cb_np = cb_s.cpu().numpy()
                b_det[:, t] = det.cpu()
                b_hud[:, t] = torch.from_numpy(hud_np)
                b_aim[:, t] = aim_s.cpu()
                b_cb[:, t] = cb_s.cpu()
                b_lp[:, t] = lp.cpu()
                b_val[:, t] = out["value"].cpu()

                dp_all.fill(0.0); dy_all.fill(0.0); btns_all.fill(0.0)
                for i in range(args.num_envs):
                    p_e, y_e, b_e = compute_hybrid_action_single(env, i, 0, det_np[i], hud_np[i], aim_np[i], cb_np[i])
                    dp_all[i, 0], dy_all[i, 0], btns_all[i, 0] = p_e, y_e, b_e
                o_dp, o_dy, o_bt = _opponent_active_actions(env, opp_cfg, nav)
                dp_all[:, 1], dy_all[:, 1], btns_all[:, 1] = o_dp, o_dy, o_bt

                et_before = [TEAM_NAME.get(int(env.players[i, 0, PF["team"]]), "T") for i in range(args.num_envs)]
                env.step({"delta_pitch": dp_all, "delta_yaw": dy_all, "buttons": btns_all})
                done_m = np.logical_or(env.terminated, env.truncated)

                rew = np.full(args.num_envs, -0.001, dtype=np.float32)
                for i in range(args.num_envs):
                    et = et_before[i]
                    w_ev = l_ev = False
                    for ev in env.events_as_dicts(i):
                        k = ev["event"]
                        if k == "player_hurt":
                            d = float(ev.get("dmg_health", 0.0))
                            at = TEAM_NAME.get(int(ev.get("attacker_team", 0)), "")
                            vt = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                            if at == et and vt != et:
                                rew[i] += 0.025 * d
                            elif vt == et and at != et:
                                rew[i] -= 0.015 * d
                        elif k == "player_death":
                            vt = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                            if vt and vt != et:
                                w_ev = True
                            elif vt == et:
                                l_ev = True
                    if done_m[i]:
                        if w_ev and not l_ev:
                            rew[i] += 3.0; ep_k += 1
                        elif l_ev:
                            rew[i] -= 2.0; ep_d += 1
                b_rew[:, t] = torch.from_numpy(rew)
                b_done[:, t] = torch.from_numpy(done_m.astype(np.float32))
                hidden = out["hidden"]
                if np.any(done_m):
                    hidden = hidden * torch.from_numpy((~done_m).astype(np.float32)).to(device).view(1, args.num_envs, 1)

            total_steps += args.num_envs * rollout_len
            with torch.no_grad():
                rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
                hud_l = torch.from_numpy(extract_legal_self_hud_batch(env, slot=0)).to(device)
                det_l, _ = eyes.extract(torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device), spatial_hw=(SPATIAL_H, SPATIAL_W))
                last_v = policy(det_l, hud_l, hidden)["value"].cpu()

            adv = torch.zeros((args.num_envs, rollout_len), dtype=torch.float32)
            lg = torch.zeros(args.num_envs, dtype=torch.float32)
            for t in reversed(range(rollout_len)):
                nv = last_v if t == rollout_len - 1 else b_val[:, t + 1]
                nd = 1.0 - b_done[:, t]
                delta = b_rew[:, t] + gamma * nv * nd - b_val[:, t]
                lg = delta + gamma * lam * nd * lg
                adv[:, t] = lg
            ret = adv + b_val
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

            policy.train()
            d_det, d_hud = b_det.to(device), b_hud.to(device)
            d_aim, d_cb = b_aim.to(device), b_cb.to(device)
            d_olp, d_adv, d_ret, d_h0 = b_lp.to(device), adv.to(device), ret.to(device), init_h.to(device)
            for _ in range(4):
                out = policy(d_det, d_hud, d_h0)
                ad = torch.distributions.Normal(out["aim_mean"], out["aim_std"])
                cd = torch.distributions.Bernoulli(logits=out["c_logits"])
                nlp = ad.log_prob(d_aim).sum(dim=-1) + cd.log_prob(d_cb).sum(dim=-1)
                ent = ad.entropy().sum(dim=-1) + cd.entropy().sum(dim=-1)
                ratio = torch.exp((nlp - d_olp).clamp(-4.0, 4.0))
                pg = -torch.min(ratio * d_adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * d_adv).mean()
                vl = 0.5 * F.smooth_l1_loss(out["value"], d_ret)
                loss = pg + 0.5 * vl - 0.005 * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()

            if (upd + 1) % 8 == 0 or upd == args.updates - 1:
                fps = total_steps / max(time.perf_counter() - t0, 1e-3)
                latest_p = out_dir / "combat_latest.pt"
                torch.save({"policy": policy.state_dict(), "eyes_ckpt": eyes.ckpt_path, "hidden_dim": 128}, latest_p)
                ev = _eval_combat_agent(latest_p, eyes, renderer, opponents=("scripted_default", "aggressive"), seeds=(0, 1))
                sw, sd = ev["scripted_default"]
                aw, ad_ = ev["aggressive"]
                kdr = ep_k / max(ep_k + ep_d, 1) * 100.0
                print(
                    f"  [CombatPPO {upd+1:2d}/{args.updates}] steps={total_steps:6d} ({fps:4.0f} fps) "
                    f"rollout={kdr:4.1f}% ({ep_k}K/{ep_d}D) | "
                    f"vs_scripted={sw*100:5.1f}% ({sd:+5.1f}) vs_aggr={aw*100:5.1f}% ({ad_:+5.1f})",
                    flush=True,
                )
                log_records.append({
                    "stage": "stageD_eyes_combat_ppo",
                    "upd": upd + 1,
                    "steps": total_steps,
                    "fps": round(fps, 1),
                    "combat_win_pct": round(kdr, 1),
                    "vs_scripted_win": round(sw, 4),
                    "vs_scripted_dmg": round(sd, 1),
                    "vs_aggressive_win": round(aw, 4),
                    "vs_aggressive_dmg": round(ad_, 1),
                })
                log_path.write_text(json.dumps(log_records, indent=2))
                sc_now = (0.5 * (sw + aw), 0.5 * (sd + ad_))
                if sc_now > best_score:
                    best_score = sc_now
                    torch.save({"policy": policy.state_dict(), "eyes_ckpt": eyes.ckpt_path, "hidden_dim": 128, "eval": ev}, best_path)
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
