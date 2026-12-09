"""Combat yardstick for the human prior: does a policy turn toward a visible enemy, fire when
on target, and how long after an enemy appears does it shoot. Used on the held-out human
samples (`scripts/eval_human_prior.py`) and on closed-loop runs in the simulator.

Angles come from the observation itself: per other player, features 8/9 are the sin/cos of
the bearing to its chest point (feet + 46 u) relative to the view yaw and feature 10 the
pitch offset / 90. "Nearest" enemy = the visible living enemy with the smallest angle.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.human_prior_policy import (
    OBS_OTHER,
    OBS_SELF,
    OBS_SOUND,
    TRAINABLE_BUTTON_NAMES,
    TRAINABLE_BUTTONS,
    HumanPriorHistoryPolicy,
    HumanPriorPolicy,
    ObsHistory,
)

OBS_CLAMP = 5.0
FIRE = TRAINABLE_BUTTON_NAMES.index("fire")
MOVE_KEYS = 4  # forward, back, left, right come first
STEPS_PER_SECOND = 16


def wrap_deg(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def nearest_enemy_error(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(yaw error, pitch error, visible) per row: the turn in degrees that would put the view
    on the nearest visible enemy's chest (0 where none is visible)."""
    n = (obs.shape[1] - OBS_SELF - OBS_SOUND) // OBS_OTHER
    b = obs[:, OBS_SELF : OBS_SELF + n * OBS_OTHER].astype(np.float32).reshape(-1, n, OBS_OTHER)
    vis = (b[:, :, 0] > 0.5) & (b[:, :, 1] > 0.5) & (b[:, :, 2] > 0.5) & (b[:, :, 3] > 0.5)
    yaw = np.degrees(np.arctan2(b[:, :, 8], b[:, :, 9]))
    pitch = b[:, :, 10] * 90.0
    k = np.where(vis, np.hypot(yaw, pitch), np.inf).argmin(axis=1)
    rows = np.arange(len(obs))
    seen = vis.any(axis=1)
    return np.where(seen, yaw[rows, k], 0.0), np.where(seen, pitch[rows, k], 0.0), seen


def ego_los_error(players: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`nearest_enemy_error` from the simulator's player buffer `[B, P, PLAYER_FEATS]` (ego in
    slot 0) with "visible" = the ego's own line of sight to a living enemy, in any direction
    (its `los_mask`), whether or not the observation shows that enemy. Angles go from the
    ego's eye to the enemy's chest point (feet + 46 u, 34 u ducked), as in the observation."""
    from cs2rl.sim.env import PF

    b, p = players.shape[:2]
    me = players[:, 0].astype(np.float64)
    enemy = (players[:, :, PF["alive"]] > 0) & (players[:, :, PF["active"]] > 0) & (players[:, :, PF["team"]] != players[:, :1, PF["team"]])
    vis = enemy & (((players[:, 0, PF["los_mask"]].astype(np.int64)[:, None] >> np.arange(p)[None, :]) & 1) > 0)
    eye = me[:, PF["pos"] : PF["pos"] + 3].copy()
    eye[:, 2] += 64.0 - 18.0 * me[:, PF["duck"]]
    to = players[:, :, PF["pos"] : PF["pos"] + 3].astype(np.float64)
    to[:, :, 2] += 46.0 - 12.0 * players[:, :, PF["duck"]]
    to -= eye[:, None, :]
    yaw = wrap_deg(np.degrees(np.arctan2(to[:, :, 1], to[:, :, 0])) - me[:, None, PF["yaw"]])
    pitch = -np.degrees(np.arctan2(to[:, :, 2], np.hypot(to[:, :, 0], to[:, :, 1]))) - me[:, None, PF["pitch"]]
    k = np.where(vis, np.hypot(yaw, pitch), np.inf).argmin(axis=1)
    rows = np.arange(b)
    seen = vis.any(axis=1)
    return np.where(seen, yaw[rows, k], 0.0), np.where(seen, pitch[rows, k], 0.0), seen


def quantiles(x: np.ndarray, qs: tuple[int, ...]) -> dict[str, float] | None:
    if len(x) == 0:
        return None
    return {f"p{q}": float(v) for q, v in zip(qs, np.percentile(x, qs))}


def aim_stats(err_yaw: np.ndarray, err_pitch: np.ndarray, d_yaw: np.ndarray, d_pitch: np.ndarray, min_angle: float = 1.0) -> dict:
    """Angle to the enemy before and after a turn, over the steps where it is above `min_angle`."""
    err_yaw, err_pitch, d_yaw, d_pitch = (np.asarray(x, dtype=np.float64) for x in (err_yaw, err_pitch, d_yaw, d_pitch))
    before = np.hypot(err_yaw, err_pitch)
    after = np.hypot(wrap_deg(err_yaw - d_yaw), err_pitch - d_pitch)
    sel = before > min_angle
    if not sel.any():
        return {"n": 0}
    cut = before[sel] - after[sel]
    return {
        "n": int(sel.sum()),
        "reduces_angle_rate": float((cut > 1e-6).mean()),  # a zero turn does not count
        "no_turn_rate": float(((d_yaw[sel] == 0) & (d_pitch[sel] == 0)).mean()),
        "median_reduction_deg": float(np.median(cut)),
        "median_reduction_fraction": float(np.median(cut / before[sel])),
        "mean_reduction_deg": float(cut.mean()),
        "median_angle_before_deg": float(np.median(before[sel])),
    }


def fire_stats(angle: np.ndarray, visible: np.ndarray, fire: np.ndarray) -> dict:
    """Mean of `fire` (bool or probability) on target, off target and with no enemy visible."""
    out = {}
    for name, sel in (("on_target_le_2deg", visible & (angle <= 2.0)), ("off_target_gt_10deg", visible & (angle > 10.0)), ("no_enemy_visible", ~visible)):
        out[name] = float(fire[sel].mean()) if sel.any() else None
        out[f"n_{name}"] = int(sel.sum())
    return out


def time_to_first_fire(
    visible: np.ndarray, fire: np.ndarray, cont: np.ndarray, valid: np.ndarray | None = None,
    min_gap: int = STEPS_PER_SECOND, horizon: int = 3 * STEPS_PER_SECOND, first_sighting: bool = False,
) -> dict:  # fmt: skip
    """Encounters in a flat sequence of steps and the delay to the first `fire` step.

    `cont[i]` says step i directly follows step i-1 of the same ego in the same episode. An
    encounter starts at a visible step that follows at least `min_gap` consecutive steps with
    no enemy visible; with `first_sighting` the first visible step of an episode also counts,
    however early. `valid` (default all) restricts the starts. The first fire is looked for
    from the start step up to `horizon` steps later in the same episode.
    """
    visible, fire, cont = (np.asarray(x).astype(bool) for x in (visible, fire, cont))
    n = len(visible)
    idx = np.arange(n)
    reset = visible | ~cont
    last = np.maximum.accumulate(np.where(reset, idx, -1))
    hidden_run = np.where(visible, 0, idx - last + (~visible[np.maximum(last, 0)]).astype(np.int64))  # hidden steps ending here
    hidden_run[last < 0] = 0
    prev_run = np.concatenate([[0], hidden_run[:-1]])
    start = visible & cont & (prev_run >= min_gap)
    if first_sighting:
        episode_start = np.maximum.accumulate(np.where(~cont, idx, 0))
        seen_before = np.cumsum(visible) - np.cumsum(visible)[episode_start] + visible[episode_start]
        start |= visible & (seen_before == 1)
    if valid is not None:
        start &= valid
    s = np.flatnonzero(start)
    delay = np.full(len(s), -1, dtype=np.int64)
    alive = np.ones(len(s), dtype=bool)
    for k in range(horizon + 1):
        j = s + k
        alive &= j < n
        jc = np.minimum(j, n - 1)
        if k > 0:
            alive &= cont[jc]
        hit = alive & fire[jc] & (delay < 0)
        delay[hit] = k
    fired = delay >= 0
    out = {"encounters": int(len(s)), "fired_within_horizon_rate": float(fired.mean()) if len(s) else None}
    q = quantiles(delay[fired] / STEPS_PER_SECOND, (25, 50, 75))
    out["seconds_to_first_fire"] = q
    return out


# ------------------------------------------------------------------ policies as predictors


def load_policy(path: str, device: torch.device) -> tuple[torch.nn.Module, bool]:
    """(policy in eval mode, uses history) from a checkpoint of either trainer."""
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    if "history_offsets" in cfg:
        policy = HumanPriorHistoryPolicy(cfg["hidden"], cfg["embed"], cfg["dim"], cfg["layers"], cfg["heads"], offsets=tuple(cfg["history_offsets"]),
                                         relative=not cfg.get("no_relative", False))  # fmt: skip
    else:
        policy = HumanPriorPolicy(hidden=cfg["hidden"], embed=cfg["embed"], mask_self=tuple(cfg.get("mask_self") or ()))
    policy.load_state_dict(ckpt["state_dict"])
    return policy.to(device).eval(), "history_offsets" in cfg


def gather_history(obs: torch.Tensor, hist: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(`[B, T, D]` float observations clamped, `[B, T]` present) for the target samples `idx`:
    slot 0 is the sample itself, the others its `hist` row (-1 = absent, returned as zeros)."""
    h = hist[idx].long()
    present = torch.cat([torch.ones_like(h[:, :1], dtype=torch.bool), h >= 0], dim=1)
    x = obs[torch.cat([idx[:, None], h.clamp(min=0)], dim=1)].float().clamp(-OBS_CLAMP, OBS_CLAMP)
    return x * present[:, :, None], present


def decode(pitch: torch.Tensor, yaw: torch.Tensor, btn: torch.Tensor, space: ActionSpace, generator: torch.Generator | None = None,
           aim_temperature: float = 1.0) -> dict[str, torch.Tensor]:  # fmt: skip
    """Greedy, mean-decoded and sampled actions from the three logit heads. `aim_temperature`
    divides the pitch and yaw logits for the sampled turn only (buttons are sampled as they are)."""
    pc = torch.as_tensor(space.pitch_centers, device=pitch.device, dtype=torch.float32)
    yc = torch.as_tensor(space.yaw_centers, device=yaw.device, dtype=torch.float32)
    pp, yp, bp = pitch.softmax(-1), yaw.softmax(-1), btn.sigmoid()
    ps = torch.multinomial((pitch / aim_temperature).softmax(-1).cpu(), 1, generator=generator).squeeze(1).to(pitch.device)
    ys = torch.multinomial((yaw / aim_temperature).softmax(-1).cpu(), 1, generator=generator).squeeze(1).to(yaw.device)
    return {
        "pitch_bin": pitch.argmax(-1), "yaw_bin": yaw.argmax(-1),
        "greedy_pitch": pc[pitch.argmax(-1)], "greedy_yaw": yc[yaw.argmax(-1)],
        "mean_pitch": (pp * pc).sum(-1), "mean_yaw": (yp * yc).sum(-1),
        "sampled_pitch": pc[ps], "sampled_yaw": yc[ys],
        "buttons": btn > 0, "button_prob": bp,
        "sampled_buttons": torch.bernoulli(bp.cpu(), generator=generator).to(btn.device) > 0.5,
    }  # fmt: skip


# ------------------------------------------------------------------ closed loop


Actor = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def policy_actor(policy: torch.nn.Module, history: bool, mode: str, device: torch.device, num_envs: int, obs_dim: int, seed: int = 0,
                 aim_temperature: float = 1.0, fire_threshold: float = 0.5, sample_keys: bool = False, force_forward_steps: int = 0) -> Actor:  # fmt: skip
    """An actor `(obs [B, D], done [B]) -> (d_pitch deg, d_yaw deg, buttons [B, 9] bool)`.
    `mode`: "greedy" (most likely bins and buttons), "mean" (expected turn, most likely
    buttons) or "sampled" (turn sampled at `aim_temperature`, buttons sampled). In the
    greedy and mean modes fire is pressed when its probability exceeds `fire_threshold`.
    `sample_keys`: the four direction keys (forward, back, left, right) are drawn
    from their probabilities each step whatever the mode; a key held 40% of the time is never
    pressed by a 0.5 threshold. `force_forward_steps`: for that many steps at the start of each
    episode the keys are replaced by forward alone, so the episode starts already moving.
    Observations are rounded to float16, as the training data is."""
    if mode not in ("greedy", "mean", "sampled"):
        raise ValueError(mode)
    space = ActionSpace()
    buf = ObsHistory(num_envs, obs_dim, policy.offsets, device) if history else None
    gen = torch.Generator().manual_seed(seed)
    age = np.zeros(num_envs, dtype=np.int64)

    @torch.no_grad()
    def act(obs: np.ndarray, done: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = torch.from_numpy(obs.astype(np.float16).astype(np.float32)).to(device).clamp(-OBS_CLAMP, OBS_CLAMP)
        if buf is not None:
            out = policy(*buf.push(x, torch.from_numpy(done.astype(bool)).to(device)))
        else:
            out = policy(x)
        d = decode(*out, space, gen, aim_temperature)
        btn = d["sampled_buttons"] if mode == "sampled" else d["buttons"]
        if mode != "sampled" and fire_threshold != 0.5:
            btn = btn.clone()
            btn[:, FIRE] = d["button_prob"][:, FIRE] > fire_threshold
        btn = btn.cpu().numpy().copy()
        if sample_keys:
            btn[:, :MOVE_KEYS] = d["sampled_buttons"][:, :MOVE_KEYS].cpu().numpy()
        if force_forward_steps:
            age[done.astype(bool)] = 0
            early = age < force_forward_steps
            btn[early, :MOVE_KEYS] = False
            btn[early, 0] = True
            age[:] += 1
        return d[f"{mode}_pitch"].cpu().numpy(), d[f"{mode}_yaw"].cpu().numpy(), btn

    return act


def run_closed_loop(actor: Actor, env, episodes_per_env: int = 4, own_los: bool = False) -> dict:
    """Run `actor` as the ego of `env` (a `FastSimVecEnv` with auto-reset) and report on the
    first `episodes_per_env` episodes of every env, so short episodes are not over-counted.
    "Visible enemy" is what the observation shows, or with `own_los` the ego's own line of
    sight in any direction (`ego_los_error`)."""
    from cs2rl.sim.env import GF, PF

    obs, _ = env.reset()
    b = env.num_envs
    done = np.ones(b, dtype=bool)
    ep = np.zeros(b, dtype=np.int64)
    rec: dict[str, list[np.ndarray]] = {k: [] for k in ("keep", "cont", "ey", "ep", "seen", "dy", "dp", "fire", "shot", "move", "speed")}
    results = np.zeros(3, dtype=np.int64)  # win, loss, timeout
    lengths: list[int] = []
    age = np.zeros(b, dtype=np.int64)
    max_steps = episodes_per_env * int(max(s.max_steps for s in env.scenarios)) + 8
    for _ in range(max_steps):
        if ep.min() >= episodes_per_env:
            break
        ego_team = env.globals[:, GF["ego_team"]].copy()
        ey, epi, seen = ego_los_error(env.players) if own_los else nearest_enemy_error(obs)
        d_pitch, d_yaw, btn = actor(obs, done)
        rec["keep"].append(ep < episodes_per_env)
        rec["cont"].append(~done)
        rec["ey"].append(ey)
        rec["ep"].append(epi)
        rec["seen"].append(seen)
        rec["dy"].append(d_yaw.astype(np.float64))
        rec["dp"].append(d_pitch.astype(np.float64))
        rec["fire"].append(btn[:, FIRE].astype(bool))
        rec["move"].append(btn[:, :4].any(axis=1))
        rec["speed"].append(np.hypot(obs[:, 8], obs[:, 9]) * 250.0)
        buttons = np.zeros((b, 12), dtype=np.float32)
        buttons[:, TRAINABLE_BUTTONS] = btn
        obs, _, term, trunc, _ = env.step({"delta_pitch": d_pitch, "delta_yaw": d_yaw, "buttons": buttons})
        done = (term | trunc).astype(bool)
        # With auto-reset the player rows of a finished env already show the next episode, so
        # on a final step a shot is known only from its hit.
        shot = (env.players[:, 0, PF["shots_fired"]] > 0) & ~done
        age += 1
        for i in np.flatnonzero(done):
            events = env.events[i, : env.n_events[i]]
            shot[i] = bool(((events[:, 0] <= 2) & (events[:, 3] == 0)).any())  # the ego hurt or killed someone
            if ep[i] < episodes_per_env:
                winner = 0
                for row in env.events[i, : env.n_events[i]]:
                    if int(row[0]) == 3:  # round_end
                        winner = int(row[7])
                results[2 if trunc[i] else 0 if winner == int(ego_team[i]) else 1] += 1
                lengths.append(int(age[i]))
            ep[i] += 1
            age[i] = 0
        rec["shot"].append(shot)
    if ep.min() < episodes_per_env:
        raise RuntimeError("some envs did not finish their episodes")
    # Flatten env by env, so each env's steps are consecutive.
    r = {k: np.stack(v).T.reshape(-1) for k, v in rec.items()}
    keep, seen = r["keep"], r["seen"]
    n = int(results.sum())
    rate = results / n
    angle = np.hypot(r["ey"], r["ep"])
    vis = keep & seen
    out = {
        "episodes": n,
        "win_rate": float(rate[0]), "loss_rate": float(rate[1]), "timeout_rate": float(rate[2]),
        "win_rate_se": float(np.sqrt(rate[0] * (1 - rate[0]) / n)),
        "loss_rate_se": float(np.sqrt(rate[1] * (1 - rate[1]) / n)),
        "timeout_rate_se": float(np.sqrt(rate[2] * (1 - rate[2]) / n)),
        "mean_episode_steps": float(np.mean(lengths)),
        "steps": int(keep.sum()),
        "share_steps_enemy_visible": float(vis.sum() / keep.sum()),
        "median_aim_error_to_visible_enemy_deg": float(np.median(angle[vis])) if vis.any() else None,
        "share_steps_holding_a_movement_key": float(r["move"][keep].mean()),
        "mean_speed_units_per_s": float(r["speed"][keep].mean()),
        "share_steps_fire_key": float(r["fire"][keep].mean()),
        "aim": aim_stats(r["ey"][vis], r["ep"][vis], r["dy"][vis], r["dp"][vis]),
        "aim_over_5deg": aim_stats(r["ey"][vis], r["ep"][vis], r["dy"][vis], r["dp"][vis], min_angle=5.0),
        "fire": fire_stats(angle[keep], seen[keep], r["fire"][keep]),
        "abs_yaw_turn_deg_enemy_visible": quantiles(np.abs(r["dy"][vis]), (50, 90, 99)),
        "share_visible_steps_within_2deg": float((angle[vis] <= 2.0).mean()) if vis.any() else None,
        "abs_yaw_turn_deg_no_enemy_visible": quantiles(np.abs(r["dy"][keep & ~seen]), (50, 90, 99)),
    }  # fmt: skip
    for name, fire in (("first_shot", r["shot"]), ("first_fire_key", r["fire"])):
        out[f"seconds_from_sighting_to_{name}"] = {
            "first_sighting_of_episode": time_to_first_fire(seen, fire, r["cont"], keep, first_sighting=True),
            "after_1s_hidden": time_to_first_fire(seen, fire, r["cont"], keep),
        }
    return out
