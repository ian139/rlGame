"""Episode statistics of a VisualActionPolicy in cs2.c (waves without auto-reset, final-state readout).

Shared by `scripts/cs2c_episode_eval.py` and the in-run evals of `scripts/train_cs2c_ppo.py`.
"""

from __future__ import annotations

import struct
from collections import Counter

import numpy as np
import torch

from cs2rl.cs2c.actions import ActionMapper
from cs2rl.cs2c.env import CS2CVecEnv
from cs2rl.cs2c.visual import jpeg_round_trip
from cs2rl.data.schema import BUTTON_NAMES
from cs2rl.live.ppo import decode_eval_action

CTX = 16
MAX_TICKS = {0: 30, 1: 60, 2: 115, 3: 60, 4: 115}  # seconds per mode (src/game/tick.cuh); 5 = scenario lengths
REASONS = {0: "none", 1: "elimination", 2: "bomb_exploded", 3: "bomb_defused", 4: "time"}


def parse_states(raw: bytes, n: int, off: dict) -> list[dict]:
    out = []
    eb = off["env_bytes"]
    for i in range(n):
        b = i * eb
        ci = struct.unpack_from("<i", raw, b + off["controlled_idx"])[0]
        p = b + off["players"] + ci * off["player_bytes"]
        out.append({
            "done": raw[b + off["done"]],
            "winner": raw[b + off["winner"]],
            "reason": raw[b + off["round_win_reason"]],
            "tick": struct.unpack_from("<i", raw, b + off["tick"])[0],
            "team": raw[p + off["p_team"]],
            "alive": raw[p + off["p_alive"]],
            "kills": struct.unpack_from("<h", raw, p + off["p_kills"])[0],
            "deaths": struct.unpack_from("<h", raw, p + off["p_deaths"])[0],
            "damage": struct.unpack_from("<f", raw, p + off["p_damage_dealt"])[0],
            "hp": struct.unpack_from("<h", raw, p + off["p_hp"])[0],
        })  # fmt: skip
    return out


_FIRE = BUTTON_NAMES.index("fire")
_DUCK = BUTTON_NAMES.index("duck")
STILL_SPEED = 80.0  # u/s: below about a third of rifle run speed cs2.c's move inaccuracy is small


class Behaviour:
    """Per-episode behaviour from the privileged obs (nearest enemy) and the decoded actions.

    Answers "does the win come from aim/fire or from movement and positioning": time to first enemy
    line of sight (LOS), reaction (first LOS -> first shot with LOS), time and distance of the first
    hit, how often LOS is (re)gained (peeks), aim error on LOS steps and on shots, firing without
    LOS, movement speed (all steps and when firing; cs2.c models move inaccuracy) and crouching.
    Obs 15 is the hit marker, 19 enemy distance / 2000, 20 / 21 yaw / pitch error to the enemy's
    chest (/180, /90), 22 LOS, 3 / 4 velocity / 320, 10 duck amount.
    """

    def __init__(self, n: int, dev: torch.device) -> None:
        z = lambda: torch.zeros(n, device=dev)  # noqa: E731
        self.first = {k: torch.full((n,), -1.0, device=dev) for k in ("los", "fire_los", "hit")}
        self.dist = {k: torch.full((n,), float("nan"), device=dev) for k in ("los", "hit")}
        self.sums = {k: z() for k in ("steps", "los", "peeks", "fire", "fire_los", "fire_nolos", "aim_los", "aim_fire",
                                      "speed", "speed_fire", "still_fire", "duck", "hits")}  # fmt: skip
        self.prev_los = torch.zeros(n, dtype=torch.bool, device=dev)
        self.prev_hm = z()

    def pre(self, priv: torch.Tensor, buttons: torch.Tensor, t: int, live: torch.Tensor) -> None:
        """Before the step: the obs the action was chosen from and the action."""
        lv = live.float()
        los = (priv[:, 22] > 0.5) & (priv[:, 19] > 0)
        fire = buttons[:, _FIRE] > 0.5
        dist = priv[:, 19] * 2000.0
        aim = torch.hypot(priv[:, 20] * 180.0, priv[:, 21] * 90.0)
        speed = torch.hypot(priv[:, 3], priv[:, 4]) * 320.0
        s = self.sums
        s["steps"] += lv
        s["los"] += lv * los
        s["peeks"] += lv * (los & ~self.prev_los)
        s["fire"] += lv * fire
        s["fire_los"] += lv * (fire & los)
        s["fire_nolos"] += lv * (fire & ~los)
        s["aim_los"] += lv * los * aim
        s["aim_fire"] += lv * (fire & los) * aim
        s["speed"] += lv * speed
        s["speed_fire"] += lv * fire * speed
        s["still_fire"] += lv * (fire & (speed < STILL_SPEED))
        s["duck"] += lv * ((priv[:, 10] > 0.5) | (buttons[:, _DUCK] > 0.5))
        new = live & los & (self.first["los"] < 0)
        self.first["los"][new] = t
        self.dist["los"][new] = dist[new]
        new = live & fire & los & (self.first["fire_los"] < 0)
        self.first["fire_los"][new] = t
        self.prev_los = los
        self._dist_now = dist

    def post(self, priv: torch.Tensor, t: int, live: torch.Tensor) -> None:
        """After the step: a rise of the hit marker is a hit dealt during it."""
        hm = priv[:, 15]
        hit = live & (hm > self.prev_hm + 1e-4)
        self.sums["hits"] += hit.float()
        new = hit & (self.first["hit"] < 0)
        self.first["hit"][new] = t
        self.dist["hit"][new] = self._dist_now[new]
        self.prev_hm = hm.clone()

    def episodes(self) -> list[dict]:
        cols = {f"first_{k}": v for k, v in self.first.items()} | {f"dist_{k}": v for k, v in self.dist.items()}
        cols |= {f"n_{k}": v for k, v in self.sums.items()}
        arr = {k: v.cpu().numpy() for k, v in cols.items()}
        return [{k: float(v[i]) for k, v in arr.items()} for i in range(len(arr["n_steps"]))]


def summarize_behaviour(eps: list[dict]) -> dict:
    """Aggregate `Behaviour.episodes()` rows (steps are 1/16 s)."""
    def col(k):
        return np.array([e[k] for e in eps], dtype=float)

    def med(x):
        x = x[np.isfinite(x)]
        return float(np.median(x)) if len(x) else None

    def ratio(a, b):
        return float(col(a).sum() / max(col(b).sum(), 1.0))

    fl, ff, fh = col("first_los"), col("first_fire_los"), col("first_hit")
    both = (fl >= 0) & (ff >= 0)
    return {
        "los_ever_frac": float(np.mean(fl >= 0)),
        "first_los_step_p50": med(np.where(fl >= 0, fl, np.nan)),
        "dist_first_los_p50": med(col("dist_los")),
        "reaction_steps_p50": med(np.where(both, ff - fl, np.nan)),
        "first_hit_frac": float(np.mean(fh >= 0)),
        "first_hit_step_p50": med(np.where(fh >= 0, fh, np.nan)),
        "dist_first_hit_p50": med(col("dist_hit")),
        "peeks_mean": float(col("n_peeks").mean()),
        "los_step_frac": ratio("n_los", "n_steps"),
        "fire_step_frac": ratio("n_fire", "n_steps"),
        "fire_given_los": ratio("n_fire_los", "n_los"),
        "fire_nolos_frac_of_shots": ratio("n_fire_nolos", "n_fire"),
        "aim_err_los_mean_deg": ratio("n_aim_los", "n_los"),
        "aim_err_fire_mean_deg": ratio("n_aim_fire", "n_fire_los"),
        "hits_per_los_shot": ratio("n_hits", "n_fire_los"),
        "speed_mean": ratio("n_speed", "n_steps"),
        "speed_fire_mean": ratio("n_speed_fire", "n_fire"),
        "still_fire_frac": ratio("n_still_fire", "n_fire"),
        "duck_frac": ratio("n_duck", "n_steps"),
    }


@torch.no_grad()
def run_episodes(policy, env: CS2CVecEnv, off: dict, *, waves: int, cap: int, seed0: int,
                 jpeg_quality: int | None = None) -> dict:
    """`waves` x num_envs episodes with the eval decoder; aggregate stats (see `scripts/cs2c_episode_eval.py`)."""
    dev = env.device
    mapper = ActionMapper(device=dev)
    was_training = policy.training
    policy.eval()
    eps: list[dict] = []
    n = env.n
    for wave in range(waves):
        obs = env.reset(seed=seed0 + wave)
        los0 = (obs["priv"][:, 22] > 0.5).float().cpu().numpy()
        ring = torch.zeros((n, CTX, policy.cfg.d_model), device=dev)
        valid = torch.zeros((n, CTX), dtype=torch.bool, device=dev)
        length = torch.zeros(n, dtype=torch.long, device=dev)
        ret = torch.zeros(n, device=dev)
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        beh = Behaviour(n, dev)
        for t in range(cap):
            rgb = jpeg_round_trip(obs["rgb"], jpeg_quality)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feat, _ = policy.encode_frames(rgb.permute(0, 3, 1, 2))
            ring = torch.roll(ring, -1, dims=1)
            valid = torch.roll(valid, -1, dims=1)
            ring[:, -1], valid[:, -1] = feat.float(), True
            outs = policy.forward_from_frame_features(ring, valid_frames=valid)
            last = {k: v[:, -1] for k, v in outs.items() if torch.is_tensor(v) and v.ndim >= 2}
            act = decode_eval_action(last, aim_deterministic=True, fire_threshold=0.35)
            live = ~ended
            beh.pre(obs["priv"], act["buttons"], t, live)
            obs = env.step(mapper(act["pitch_bin"], act["yaw_bin"], act["buttons"]), auto_reset=False)
            beh.post(obs["priv"], t, live)
            ret += obs["reward"] * live
            length += live.long()
            ended |= obs["done"].bool()
            if bool(ended.all()):
                break
        for i, (st, bh) in enumerate(zip(parse_states(env.read_states(), n, off), beh.episodes())):
            st.update(bh)
            st.update(length=int(length[i]), ret=float(ret[i]), los_at_spawn=float(los0[i]),
                      win=int(st["winner"] == st["team"] + 1), finished=int(bool(ended[i])))  # fmt: skip
            eps.append(st)
    policy.train(was_training)
    lens = np.array([x["length"] for x in eps], dtype=float)
    return {
        "episodes": len(eps),
        "finished_frac": float(np.mean([x["finished"] for x in eps])),
        "length_steps": {q: float(np.percentile(lens, q)) for q in (10, 25, 50, 75, 90)} | {"mean": float(lens.mean())},
        "length_sec_median": float(np.median(lens) / 16.0),
        "win_rate": float(np.mean([x["win"] for x in eps])),
        "agent_died_frac": float(np.mean([1 - x["alive"] for x in eps])),
        "end_reasons": dict(Counter(REASONS.get(x["reason"], str(x["reason"])) for x in eps)),
        "kills_mean": float(np.mean([x["kills"] for x in eps])),
        "deaths_mean": float(np.mean([x["deaths"] for x in eps])),
        "damage_mean": float(np.mean([x["damage"] for x in eps])),
        "return_mean": float(np.mean([x["ret"] for x in eps])),
        "enemy_los_at_spawn_frac": float(np.mean([x["los_at_spawn"] for x in eps])),
        "agent_team_ct_frac": float(np.mean([x["team"] for x in eps])),
        "behaviour": summarize_behaviour(eps),
        "behaviour_won": summarize_behaviour([x for x in eps if x["win"]]) if any(x["win"] for x in eps) else None,
    }
