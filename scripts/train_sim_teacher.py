"""Train a privileged state-based teacher with PPO in the fast simulator.

The policy sees the simulator's "privileged" observation (true state of every player) and
emits the live action space: 65 mu-law pitch bins, 65 mu-law yaw bins and the 12 buttons
(only movement, fire and reload are trainable; the rest stay released). Opponents are the
simulator's scripted bots; rewards are the shared live reward terms.

Provisional: the simulator's combat has not been validated against live CS2 yet (see
`scripts/validate_fast_sim.py` and `validate_fast_sim_live.py`), so treat anything this
teacher learns about shooting as unverified.

Usage: python scripts/train_sim_teacher.py --out runs/sim_teacher_v0 --minutes 15
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv, default_sim_scenarios
from cs2rl.sim.fingerprint import compute_fingerprint
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_labels

TRAINABLE_BUTTONS = (0, 1, 2, 3, 4, 5, 6, 7, 9)  # forward back left right jump duck walk fire reload
EV_ROUND_END = 3


def critic_state(env: FastSimVecEnv) -> np.ndarray:
    """Privileged critic input: true state of every slot plus the episode clock, `[B, P*14+1]`."""
    p = env.players
    ego_team = p[:, :1, PF["team"]]
    yaw = np.radians(p[..., PF["yaw"]])
    feats = np.stack(
        [
            p[..., PF["alive"]], p[..., PF["health"]] / 100.0, (p[..., PF["team"]] == ego_team).astype(np.float32),
            p[..., PF["pos"]] / 4096.0, p[..., PF["pos"] + 1] / 4096.0, p[..., PF["pos"] + 2] / 512.0,
            p[..., PF["vel"]] / 250.0, p[..., PF["vel"] + 1] / 250.0, p[..., PF["vel"] + 2] / 250.0,
            np.sin(yaw), np.cos(yaw), p[..., PF["pitch"]] / 90.0, p[..., PF["duck"]], p[..., PF["clip"]] / 30.0,
        ],
        axis=-1,
    )  # fmt: skip
    feats = feats * p[..., PF["active"], None]
    clock = (env.globals[:, GF["step"]] / np.maximum(env.globals[:, GF["max_steps"]], 1.0))[:, None]
    return np.concatenate([feats.reshape(len(p), -1), clock], axis=1).astype(np.float32)


class TeacherPolicy(nn.Module):
    """Actor on the (legal or privileged) observation; the critic is shared with the actor
    trunk, or with `critic_dim` set, a separate network on privileged state (asymmetric)."""

    def __init__(self, obs_dim: int, hidden: int = 256, critic_dim: int | None = None) -> None:
        super().__init__()
        self.critic_net = None
        if critic_dim is not None:
            self.critic_net = nn.Sequential(
                nn.Linear(critic_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1)
            )
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.pitch = nn.Linear(hidden, 65)
        self.yaw = nn.Linear(hidden, 65)
        self.buttons = nn.Linear(hidden, len(TRAINABLE_BUTTONS))
        self.value = nn.Linear(hidden, 1)
        for head in (self.pitch, self.yaw, self.buttons):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def dists(self, obs: torch.Tensor, cstate: torch.Tensor | None = None):
        h = self.trunk(obs)
        value = self.value(h) if self.critic_net is None else self.critic_net(cstate)
        return (
            torch.distributions.Categorical(logits=self.pitch(h)),
            torch.distributions.Categorical(logits=self.yaw(h)),
            torch.distributions.Bernoulli(logits=self.buttons(h)),
            value.squeeze(-1),
        )

    def act(self, obs: torch.Tensor, cstate: torch.Tensor | None = None, greedy: bool = False):
        dp, dy, db, v = self.dists(obs, cstate)
        if greedy:
            pitch, yaw, btn = dp.logits.argmax(-1), dy.logits.argmax(-1), (db.logits > 0).float()
        else:
            pitch, yaw, btn = dp.sample(), dy.sample(), db.sample()
        logp = dp.log_prob(pitch) + dy.log_prob(yaw) + db.log_prob(btn).sum(-1)
        return pitch, yaw, btn, logp, v

    def evaluate(self, obs, pitch, yaw, btn, cstate=None):
        dp, dy, db, v = self.dists(obs, cstate)
        logp = dp.log_prob(pitch) + dy.log_prob(yaw) + db.log_prob(btn).sum(-1)
        ent = dp.entropy() + dy.entropy() + db.entropy().sum(-1)
        return logp, ent, v


class SetTeacherPolicy(nn.Module):
    """Same interface as `TeacherPolicy` on a set encoder (`HumanPriorPolicy`): the other
    players are encoded one by one and pooled, so one policy handles 2 to 10 players."""

    critic_net = None

    def __init__(self, hidden: int = 512, embed: int = 192) -> None:
        super().__init__()
        from cs2rl.sim.human_prior_policy import HumanPriorPolicy

        self.net = HumanPriorPolicy(hidden=hidden, embed=embed)
        for head in (self.net.pitch, self.net.yaw, self.net.buttons):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def dists(self, obs: torch.Tensor, cstate: torch.Tensor | None = None):
        return self.net.dists(obs)

    act = TeacherPolicy.act
    evaluate = TeacherPolicy.evaluate


def make_policy(arch: str, obs_dim: int, critic_dim: int | None = None) -> nn.Module:
    if arch == "set":
        return SetTeacherPolicy()
    return TeacherPolicy(obs_dim, critic_dim=critic_dim)


def load_teacher(path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """The actor of a checkpoint written by this trainer, in eval mode (either architecture)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = make_policy(ckpt.get("arch", "mlp"), ckpt["obs_dim"])
    policy.load_state_dict({k: v for k, v in ckpt["policy"].items() if not k.startswith("critic_net")}, strict=False)
    return policy.to(device).eval()


def greedy_actor(policy: nn.Module, device: torch.device):
    """`obs [N, D] -> (pitch deg, yaw deg, buttons [N, 12])` for `OpponentPoolEnv` league members."""
    space = ActionSpace()

    @torch.no_grad()
    def act(obs: np.ndarray):
        pitch, yaw, btn, _, _ = policy.act(torch.from_numpy(np.ascontiguousarray(obs)).to(device), greedy=True)
        a = to_env_action(pitch, yaw, btn)
        return space.dequantize_pitch(a["pitch_bin"]), space.dequantize_yaw(a["yaw_bin"]), a["buttons"]

    return act


def to_env_action(pitch: torch.Tensor, yaw: torch.Tensor, btn: torch.Tensor) -> dict[str, np.ndarray]:
    buttons = np.zeros((len(pitch), 12), dtype=np.float32)
    buttons[:, TRAINABLE_BUTTONS] = btn.cpu().numpy()
    return {"pitch_bin": pitch.cpu().numpy(), "yaw_bin": yaw.cpu().numpy(), "buttons": buttons}


class EpisodeStats:
    """Episode outcomes from the step outputs (the env auto-resets, so read events, not state)."""

    def __init__(self, n: int) -> None:
        self.ret = np.zeros(n)
        self.len = np.zeros(n, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.returns: list[float] = []
        self.lengths: list[int] = []
        self.wins = self.losses = self.timeouts = 0

    def update(self, env: FastSimVecEnv, ego_team: np.ndarray, reward: np.ndarray, term: np.ndarray, trunc: np.ndarray) -> None:
        self.ret += reward
        self.len += 1
        done = (term | trunc).astype(bool)
        for b in np.flatnonzero(done):
            winner = 0
            for row in env.events[b, : env.n_events[b]]:
                if int(row[0]) == EV_ROUND_END:
                    winner = int(row[7])
            if trunc[b]:
                self.timeouts += 1
            elif winner == int(ego_team[b]):
                self.wins += 1
            else:
                self.losses += 1  # ego died or the enemy team won
            self.returns.append(float(self.ret[b]))
            self.lengths.append(int(self.len[b]))
            self.ret[b] = 0.0
            self.len[b] = 0

    def summary(self) -> dict[str, float]:
        n = self.wins + self.losses + self.timeouts
        if n == 0:
            raise RuntimeError("no episodes finished in this window")
        return {
            "episodes": n,
            "win_rate": self.wins / n,
            "win_rate_se": float(np.sqrt(max(self.wins / n * (1 - self.wins / n), 1e-12) / n)),
            "loss_rate": self.losses / n,
            "timeout_rate": self.timeouts / n,
            "mean_return": float(np.mean(self.returns)),
            "mean_episode_steps": float(np.mean(self.lengths)),
            "mean_episode_seconds": float(np.mean(self.lengths)) / 16.0,
        }


def evaluate(
    env: FastSimVecEnv, policy: TeacherPolicy, device: torch.device, steps: int, seed: int, eval_names: tuple[str, ...],
    greedy: bool = False,
) -> dict[str, float]:
    """Fixed evaluation: the `eval_names` scenarios, unshaped reward; sampled or greedy actions."""
    saved = {k: env.core.get_param("sim", k) for k in ("nav_shaping_coef", "timeout_penalty", "spawn_jitter_yaw")}
    for k in saved:
        env.core.set_param("sim", k, 0.0)
    env.set_scenarios(eval_names)
    shares = getattr(env, "shares", None)
    if shares is not None:  # with an opponent pool the fixed evaluation is against scripted v2 only
        env.set_shares({"scripted_v2": 1.0})
    try:
        return _evaluate(env, policy, device, steps, seed, greedy)
    finally:
        for k, v in saved.items():
            env.core.set_param("sim", k, v)
        if shares is not None:
            env.set_shares(shares)


def _evaluate(env: FastSimVecEnv, policy: TeacherPolicy, device: torch.device, steps: int, seed: int, greedy: bool) -> dict[str, float]:
    obs, _ = env.reset(seed)
    stats = EpisodeStats(env.num_envs)
    for _ in range(steps):
        ego_team = env.globals[:, GF["ego_team"]].copy()
        with torch.no_grad():
            cs = torch.from_numpy(critic_state(env)).to(device) if policy.critic_net is not None else None
            pitch, yaw, btn, _, _ = policy.act(torch.from_numpy(obs).to(device), cs, greedy=greedy)
        obs, reward, term, trunc, _ = env.step(to_env_action(pitch, yaw, btn))
        stats.update(env, ego_team, reward, term, trunc)
    return stats.summary()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--kind", choices=["duel", "all", "full", "evalv2", "fullevalv2"], default="duel", help="full = 30-60 s sim rounds; evalv2 = the live eval set v2 (retakes as elimination) plus the other short scenarios; fullevalv2 = full rounds plus eval set v2")
    ap.add_argument("--arch", choices=["mlp", "set"], default="mlp", help="set = set encoder over the other players (2-10 players with one policy)")
    ap.add_argument("--opponents", default="", help="enemy mix by episode, e.g. scripted_v2:0.4,scripted_v1:0.2,league:0.3,fitted:0.1 (empty = the fitted bot only)")
    ap.add_argument("--teammates", choices=["fitted", "scripted_v2", "scripted_v1"], default="scripted_v2", help="with --opponents: who drives the ego's teammates")
    ap.add_argument("--aim-hint", type=int, default=0, choices=[0, 1, 2], help="observation schema 5: own-view flag and fine aim error to the visible point, for the ego (1) or every player (2); needs --live-compat")
    ap.add_argument("--fight-weight", type=float, default=1.0, help="imitation loss weight of steps whose observation shows a visible enemy (walking steps weigh 1)")
    ap.add_argument("--stuck-weight", type=float, default=1.0, help="imitation loss weight of steps where the teacher presses a direction key while the ego moves slower than 100 u/s")
    ap.add_argument("--league-final", type=float, default=None, help="league share of episodes at the end of --league-ramp-updates PPO updates (default: stays at its --opponents share); the other kinds shrink in proportion")
    ap.add_argument("--league-ramp-updates", type=int, default=300)
    ap.add_argument("--resume", action="store_true", help="continue from --out/state.pt if it exists (policy, optimiser, league, KL anchor, counters); --minutes is then this job's budget")
    ap.add_argument("--league-every", type=int, default=50, help="PPO updates between league snapshots of the learner")
    ap.add_argument("--league-size", type=int, default=6, help="most recent snapshots kept as opponents")
    ap.add_argument("--obs-mode", choices=["privileged", "legal"], default="privileged")
    ap.add_argument("--asym-critic", action="store_true", help="critic sees privileged state, actor the observation")
    ap.add_argument("--live-compat", action="store_true", help="blank features a live snapshot cannot supply")
    ap.add_argument("--nav-hint", type=int, default=0, choices=[0, 1, 2], help="observation schema 4: walking hint toward the legal goal for the ego (1) or every player (2); needs --live-compat")
    ap.add_argument("--max-env-steps", type=float, default=float("inf"))
    ap.add_argument("--nav-shaping-coef", type=float, default=0.0, help="potential-based shaping on walking distance to the nearest enemy (per unit)")
    ap.add_argument("--timeout-penalty", type=float, default=0.0, help="reward added when the episode hits its step limit")
    ap.add_argument("--warmstart-updates", type=int, default=0, help="first N updates imitate the scripted teacher (DAgger in the sim) instead of PPO")
    ap.add_argument("--kl-anchor", type=float, default=0.0, help="after the warm start: coefficient on KL(warm-start policy || policy), decaying linearly to 0")
    ap.add_argument("--kl-anchor-updates", type=int, default=300, help="updates over which the KL anchor decays to 0")
    ap.add_argument(
        "--perturb-frac", type=float, default=0.0,
        help="PPO phase: share of envs per rollout driven by a noisy version of the scripted teacher; on those "
        "steps the policy is trained to give the scripted teacher's action (states it did not choose)",
    )
    ap.add_argument("--kl-anchor-floor", type=float, default=0.0, help="the KL anchor coefficient never decays below this")
    ap.add_argument("--spawn-jitter-yaw", type=float, default=0.0, help="training only: random yaw offset at spawn (degrees, +-), so off-target states are in the training distribution")
    ap.add_argument("--spawn-jitter-pos", type=float, default=0.0, help="random spawn offset (units, +-), in training and in the trainer's own evaluations")
    ap.add_argument("--teacher-version", type=int, default=1, help="scripted teacher version (2 = human-shaped view movement)")
    ap.add_argument("--teacher-aim-height", type=float, default=61.0, help="scripted teacher aim point above the enemy's feet (61 = head)")
    ap.add_argument("--curriculum", action="store_true", help="kind=full only: short duels first, then mixed, then full rounds (needs --max-env-steps)")
    ap.add_argument("--eval-only", type=str, default=None, help="checkpoint to evaluate instead of training")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.kind == "full":
        from cs2rl.sim.scenarios import FULL_ROUND_SCENARIOS

        scenarios = FULL_ROUND_SCENARIOS
        if args.curriculum:
            if not np.isfinite(args.max_env_steps):
                raise SystemExit("--curriculum needs --max-env-steps to schedule its phases")
            scenarios = (*FULL_ROUND_SCENARIOS, *default_sim_scenarios())
    elif args.kind == "fullevalv2":
        from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS

        scenarios = (*FULL_ROUND_SCENARIOS, *EVAL_V2_SCENARIOS)
    elif args.kind == "evalv2":
        from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS

        extra = tuple(s for s in default_sim_scenarios() if s.name not in {e.name for e in EVAL_V2_SCENARIOS})
        scenarios = (*EVAL_V2_SCENARIOS, *extra)
    else:
        scenarios = tuple(s for s in default_sim_scenarios() if args.kind == "all" or s.kind == "duel")
    names = tuple(s.name for s in scenarios)
    if args.kind == "fullevalv2":
        eval_names = names
    elif args.kind == "full":
        eval_names = tuple(n for n in names if n.startswith("sim_"))
    elif args.kind == "evalv2":
        eval_names = tuple(s.name for s in EVAL_V2_SCENARIOS)
    else:
        eval_names = names
    short_names = tuple(n for n in names if n not in eval_names)
    params = {("sim", "obs_live_compat"): 1.0} if args.live_compat else {}
    if args.nav_hint:
        params[("sim", "obs_nav_hint")] = float(args.nav_hint)
    if args.aim_hint:
        params[("sim", "obs_aim_hint")] = float(args.aim_hint)
    if args.timeout_penalty:
        params[("sim", "timeout_penalty")] = args.timeout_penalty
    if args.spawn_jitter_yaw:
        params[("sim", "spawn_jitter_yaw")] = args.spawn_jitter_yaw
    if args.spawn_jitter_pos:
        params[("sim", "spawn_jitter_pos")] = args.spawn_jitter_pos
    if args.nav_shaping_coef:
        params[("sim", "nav_shaping_coef")] = args.nav_shaping_coef
        params[("sim", "nav_shaping_gamma")] = args.gamma
    env_cfg = FastSimConfig(
        num_envs=args.num_envs, scenarios=scenarios, seed=args.seed, obs_mode=args.obs_mode, params=params,
        retakes_as_elimination=args.kind in ("evalv2", "fullevalv2"),
    )
    if args.opponents:
        from cs2rl.sim.opponents import OpponentPoolEnv

        shares = {k: float(v) for k, v in (item.split(":") for item in args.opponents.split(","))}
        env = OpponentPoolEnv(env_cfg, shares, teammates=args.teammates, seed=args.seed)
    else:
        env = FastSimVecEnv(env_cfg)
    env.reset(args.seed)
    critic_dim = critic_state(env).shape[1] if args.asym_critic else None
    if args.arch == "set" and critic_dim is not None:
        raise SystemExit("--arch set has no asymmetric critic")
    policy = make_policy(args.arch, env.obs_dim, critic_dim).to(device)
    league: list = []
    if args.eval_only:
        policy = load_teacher(args.eval_only, device)
        result = {
            "sampled": evaluate(env, policy, device, 1500, 10_000, eval_names),
            "greedy": evaluate(env, policy, device, 1500, 10_000, eval_names, greedy=True),
        }
        print(json.dumps(result))
        (out / "eval.json").write_text(json.dumps(result, indent=1))
        return
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    b, t = args.num_envs, args.rollout
    (out / "config.json").write_text(json.dumps({**vars(args), "scenarios": names, "obs_dim": env.obs_dim, "mesh": env.mesh_source}, indent=1))

    eval_steps = 1500 if args.kind in ("full", "fullevalv2") else 400
    # Stored in every checkpoint so a labelling install can prove it builds the same observation.
    fingerprint = compute_fingerprint(env.max_players, args.obs_mode, args.live_compat, nav_hint=args.nav_hint, aim_hint=args.aim_hint)
    import copy

    def frozen(state: dict) -> nn.Module:
        net = copy.deepcopy(policy).eval()
        net.load_state_dict(state)
        for prm in net.parameters():
            prm.requires_grad_(False)
        return net

    saved_state = torch.load(out / "state.pt", map_location=device, weights_only=False) if args.resume and (out / "state.pt").is_file() else None
    league_states: list[dict] = []
    base_shares = dict(env.shares) if args.opponents else {}
    if saved_state is None:
        baseline = evaluate(env, policy, device, eval_steps, 10_000, eval_names)
        print(f"untrained policy: {baseline}", flush=True)
        log = (out / "metrics.jsonl").open("w")
        log.write(json.dumps({"update": 0, "env_steps": 0, **baseline}) + "\n")
    else:
        baseline = saved_state["baseline"]
        policy.load_state_dict(saved_state["policy"])
        opt.load_state_dict(saved_state["opt"])
        league_states = saved_state["league"]
        league = [greedy_actor(frozen(st), device) for st in league_states]
        if league:
            env.set_league(league)
        log = (out / "metrics.jsonl").open("a")
        print(f"resumed at update {saved_state['update']}, {saved_state['env_steps']:,} env steps, {len(league)} league members", flush=True)

    space = ActionSpace()
    teacher_cfg = ScriptedTeacherConfig(aim_height=args.teacher_aim_height, version=args.teacher_version)
    # Frozen copy of the warm-started policy, for the KL anchor.
    ref_policy = frozen(saved_state["ref"]) if saved_state is not None and saved_state["ref"] is not None else None
    btn_idx = list(TRAINABLE_BUTTONS)

    def train_scenarios(progress: float) -> tuple[str, ...]:
        if not args.curriculum:
            return names
        return short_names if progress < 0.3 else names if progress < 0.6 else eval_names

    phase = train_scenarios(0.0)
    env.set_scenarios(phase)
    obs_np, _ = env.reset(args.seed)
    stats = EpisodeStats(b)
    obs_buf = torch.zeros((t, b, env.obs_dim), device=device)
    pitch_buf = torch.zeros((t, b), dtype=torch.long, device=device)
    yaw_buf = torch.zeros((t, b), dtype=torch.long, device=device)
    btn_buf = torch.zeros((t, b, len(TRAINABLE_BUTTONS)), device=device)
    logp_buf = torch.zeros((t, b), device=device)
    val_buf = torch.zeros((t, b), device=device)
    pert_buf = torch.zeros((t, b), device=device)  # 1 where a perturbed actor drove the ego
    cs_buf = torch.zeros((t, b, critic_dim), device=device) if critic_dim else None
    rew_buf = torch.zeros((t, b), device=device)
    term_buf = torch.zeros((t, b), device=device)
    trunc_buf = torch.zeros((t, b), device=device)

    start = time.time()
    update = saved_state["update"] if saved_state is not None else 0
    env_steps = saved_state["env_steps"] if saved_state is not None else 0
    steps_at_start, minutes_before = env_steps, (saved_state["minutes"] if saved_state is not None else 0.0)

    def save_state() -> None:
        from cs2rl.sim.options import atomic_save

        atomic_save(
            {
                "policy": policy.state_dict(), "opt": opt.state_dict(), "update": update, "env_steps": env_steps, "league": league_states,
                "ref": None if ref_policy is None else ref_policy.state_dict(), "baseline": baseline,
                "minutes": minutes_before + (time.time() - start) / 60,
            },
            out / "state.pt",
        )  # fmt: skip

    while time.time() - start < args.minutes * 60 and env_steps < args.max_env_steps:
        update += 1
        stats.reset()
        if train_scenarios(env_steps / args.max_env_steps) != phase:
            # New episodes draw from the new set; running ones finish first.
            phase = train_scenarios(env_steps / args.max_env_steps)
            env.set_scenarios(phase)
            print(f"curriculum: now training on {len(phase)} scenarios at {env_steps:,} env steps", flush=True)
        warm = update <= args.warmstart_updates
        if args.opponents and args.league_final is not None and not warm:
            # The league's share of episodes grows as training goes on; the other kinds shrink in proportion.
            frac = min(1.0, (update - args.warmstart_updates) / max(1, args.league_ramp_updates))
            lg = base_shares.get("league", 0.0) + frac * (args.league_final - base_shares.get("league", 0.0))
            rest = max(1e-9, 1.0 - base_shares.get("league", 0.0))
            env.set_shares({k: (lg if k == "league" else v * (1.0 - lg) / rest) for k, v in {**base_shares, "league": lg}.items()})
        if not warm and args.warmstart_updates and args.kl_anchor and ref_policy is None:
            ref_policy = frozen(policy.state_dict())
            torch.save({"policy": policy.state_dict(), "obs_dim": env.obs_dim, "update": update, "obs_fingerprint": fingerprint, "arch": args.arch}, out / "warmstart.pt")
            ws_eval = {
                "sampled": evaluate(env, policy, device, eval_steps, 10_000, eval_names),
                "greedy": evaluate(env, policy, device, eval_steps, 10_000, eval_names, greedy=True),
            }
            print(f"warm-started policy after {update - 1} updates: {ws_eval}", flush=True)
            log.write(json.dumps({"update": update - 1, "env_steps": env_steps, "warmstart_eval": ws_eval}) + "\n")
            env.set_scenarios(phase)
            obs_np, _ = env.reset(args.seed + update)
            stats = EpisodeStats(b)
        # Share of envs the scripted teacher drives this rollout (DAgger mixing), 1 -> 0 over the warm start.
        beta = max(0.0, 1.0 - (update - 1) / max(1, args.warmstart_updates)) if warm else 0.0
        # Envs handed to a perturbed actor for this whole rollout (none while imitating).
        pert_env = torch.rand(b, device=device) < args.perturb_frac
        for i in range(t):
            # A copy: on CPU `from_numpy(...).to("cpu")` would share memory with the env's observation
            # buffer, which `env.step` overwrites in place before this step is stored.
            obs = torch.tensor(obs_np, device=device)
            ego_team = env.globals[:, GF["ego_team"]].copy()
            cs = torch.from_numpy(critic_state(env)).to(device) if critic_dim else None
            with torch.no_grad():
                pitch, yaw, btn, logp, val = policy.act(obs, cs)
            pert_buf[i] = 0.0 if warm else pert_env.float()  # while imitating, every step is a label step already
            if not warm and bool(pert_env.any()):
                lab = scripted_labels(env, space, teacher_cfg)
                t_pitch = torch.from_numpy(lab["pitch_bin"]).to(device)
                t_yaw = torch.from_numpy(lab["yaw_bin"]).to(device)
                t_btn = torch.from_numpy(lab["buttons"][:, btn_idx]).to(device)
                # The perturbed actor: the scripted action with a large aim error, random key
                # holds and stray shots, so the ego ends up off target, moving, mid-fight.
                n_pitch = (t_pitch + torch.randint(-6, 7, (b,), device=device)).clamp(0, 64)
                n_yaw = (t_yaw + torch.randint(-14, 15, (b,), device=device)).clamp(0, 64)
                n_btn = torch.where(torch.rand_like(t_btn) < 0.15, 1.0 - t_btn, t_btn)
                p_mask = pert_env
                step_action = to_env_action(torch.where(p_mask, n_pitch, pitch), torch.where(p_mask, n_yaw, yaw), torch.where(p_mask[:, None], n_btn, btn))
                # What is stored for those envs is the scripted teacher's clean action: the label.
                pitch = torch.where(p_mask, t_pitch, pitch)
                yaw = torch.where(p_mask, t_yaw, yaw)
                btn = torch.where(p_mask[:, None], t_btn, btn)
            elif warm:
                lab = scripted_labels(env, space, teacher_cfg)
                t_pitch = torch.from_numpy(lab["pitch_bin"]).to(device)
                t_yaw = torch.from_numpy(lab["yaw_bin"]).to(device)
                t_btn = torch.from_numpy(lab["buttons"][:, btn_idx]).to(device)
                lead = torch.rand(b, device=device) < beta
                # Execute the teacher's action where it leads, the student's elsewhere; always
                # store the teacher's action as the label.
                e_pitch, e_yaw, e_btn = torch.where(lead, t_pitch, pitch), torch.where(lead, t_yaw, yaw), torch.where(lead[:, None], t_btn, btn)
                if bool(pert_env.any()):
                    # Perturbed envs: the scripted action with a large aim error and random keys.
                    n_pitch = (t_pitch + torch.randint(-6, 7, (b,), device=device)).clamp(0, 64)
                    n_yaw = (t_yaw + torch.randint(-14, 15, (b,), device=device)).clamp(0, 64)
                    n_btn = torch.where(torch.rand_like(t_btn) < 0.15, 1.0 - t_btn, t_btn)
                    e_pitch = torch.where(pert_env, n_pitch, e_pitch)
                    e_yaw = torch.where(pert_env, n_yaw, e_yaw)
                    e_btn = torch.where(pert_env[:, None], n_btn, e_btn)
                step_action = to_env_action(e_pitch, e_yaw, e_btn)
                pitch, yaw, btn = t_pitch, t_yaw, t_btn
            else:
                step_action = to_env_action(pitch, yaw, btn)
            if critic_dim:
                cs_buf[i] = cs
            obs_np, reward, term, trunc, _ = env.step(step_action)
            stats.update(env, ego_team, reward, term, trunc)
            obs_buf[i], pitch_buf[i], yaw_buf[i], btn_buf[i], logp_buf[i], val_buf[i] = obs, pitch, yaw, btn, logp, val
            rew_buf[i] = torch.from_numpy(reward.copy()).to(device)
            term_buf[i] = torch.from_numpy(term.astype(np.float32)).to(device)
            trunc_buf[i] = torch.from_numpy(trunc.astype(np.float32)).to(device)
        env_steps += t * b
        with torch.no_grad():
            last_cs = torch.from_numpy(critic_state(env)).to(device) if critic_dim else None
            _, _, _, last_val = policy.dists(torch.from_numpy(obs_np).to(device), last_cs)
            adv = torch.zeros((t, b), device=device)
            gae = torch.zeros(b, device=device)
            for i in reversed(range(t)):
                next_val = last_val if i == t - 1 else val_buf[i + 1]
                # Terminated: no bootstrap. Truncated: the env already shows the next episode,
                # so bootstrap from this step's own value (the state before the cut).
                boot = torch.where(trunc_buf[i] > 0, val_buf[i], next_val) * (1.0 - term_buf[i])
                delta = rew_buf[i] + args.gamma * boot - val_buf[i]
                cont = (1.0 - term_buf[i]) * (1.0 - trunc_buf[i])
                gae = delta + args.gamma * args.lam * cont * gae
                adv[i] = gae
            ret = adv + val_buf

        flat = lambda x: x.reshape(t * b, *x.shape[2:])  # noqa: E731
        f_obs, f_pitch, f_yaw, f_btn = flat(obs_buf), flat(pitch_buf), flat(yaw_buf), flat(btn_buf)
        f_logp, f_adv, f_ret = flat(logp_buf), flat(adv), flat(ret)
        f_cs = flat(cs_buf) if critic_dim else None
        f_pert = flat(pert_buf)
        own = f_pert < 0.5  # steps the policy itself drove: PPO applies only there
        f_adv = (f_adv - f_adv[own].mean()) / (f_adv[own].std() + 1e-8)
        kls = []
        for _ in range(args.epochs):
            perm = torch.randperm(t * b, device=device)
            for mb in perm.chunk(args.minibatches):
                logp, ent, val = policy.evaluate(f_obs[mb], f_pitch[mb], f_yaw[mb], f_btn[mb], None if f_cs is None else f_cs[mb])
                m_own = own[mb].float()
                n_own = m_own.sum().clamp_min(1.0)
                vloss = 0.5 * ((val - f_ret[mb]).pow(2) * m_own).sum() / n_own
                # Imitation weight: fights are a small share of steps and need the finest aim.
                # Other-player blocks are 20 wide: [1] is_enemy, [3] visible.
                blocks = f_obs[mb][:, 24:-48].reshape(len(mb), -1, 20)
                w_im = 1.0 + (args.fight_weight - 1.0) * ((blocks[:, :, 1] > 0.5) & (blocks[:, :, 3] > 0.5)).any(dim=1).float()
                if args.stuck_weight != 1.0:
                    # The teacher is pressing a direction key and the ego is barely moving: it is
                    # against something. Rare steps, and the ones that teach how to get free.
                    slow = torch.hypot(f_obs[mb][:, 8], f_obs[mb][:, 9]) * 250.0 < 100.0
                    w_im = w_im * (1.0 + (args.stuck_weight - 1.0) * (slow & (f_btn[mb][:, :4].sum(dim=1) > 0)).float())
                if warm:
                    # Imitation: maximise the likelihood of the scripted teacher's action.
                    loss = -(logp * w_im).sum() / w_im.sum() + 0.5 * vloss
                else:
                    ratio = (logp - f_logp[mb]).exp()
                    pg = -(torch.min(ratio * f_adv[mb], ratio.clamp(0.8, 1.2) * f_adv[mb]) * m_own).sum() / n_own
                    loss = pg + 0.5 * vloss - args.ent_coef * (ent * m_own).sum() / n_own
                    if args.perturb_frac > 0:
                        # On steps a perturbed actor drove, imitate the scripted teacher at full weight.
                        m_pert = 1.0 - m_own
                        loss = loss + (-(logp * m_pert * w_im).sum() / (m_pert * w_im).sum().clamp_min(1.0))
                    if ref_policy is not None:
                        done_frac = (update - args.warmstart_updates - 1) / max(1, args.kl_anchor_updates)
                        coef = max(args.kl_anchor_floor, args.kl_anchor * max(0.0, 1.0 - done_frac))
                        if coef > 0:
                            with torch.no_grad():
                                rp, ry, rb, _ = ref_policy.dists(f_obs[mb], None if f_cs is None else f_cs[mb])
                            cp, cy, cb, _ = policy.dists(f_obs[mb], None if f_cs is None else f_cs[mb])
                            kl = (
                                torch.distributions.kl_divergence(rp, cp)
                                + torch.distributions.kl_divergence(ry, cy)
                                + torch.distributions.kl_divergence(rb, cb).sum(-1)
                            ).mean()
                            loss = loss + coef * kl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                kls.append(float((f_logp[mb] - logp).mean()))
        if args.opponents and not warm and (update - args.warmstart_updates) % args.league_every == 0:
            league_states.append(copy.deepcopy(policy.state_dict()))
            league_states = league_states[-args.league_size :]
            league.append(greedy_actor(frozen(league_states[-1]), device))
            league = league[-args.league_size :]
            env.set_league(league)
            print(f"league: snapshot at update {update}, {len(league)} members", flush=True)
        row = {
            "update": update, "env_steps": env_steps, "minutes": minutes_before + (time.time() - start) / 60,
            "steps_per_sec": (env_steps - steps_at_start) / (time.time() - start), "kl": float(np.mean(kls)),
            "value_loss": float(vloss), "train_scenarios": len(phase), "phase": "imitate" if warm else "ppo",
            "teacher_share": beta, "league": len(league), **stats.summary(),
        }  # fmt: skip
        log.write(json.dumps(row) + "\n")
        log.flush()
        if update % 5 == 1:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            torch.save({"policy": policy.state_dict(), "obs_dim": env.obs_dim, "update": update, "obs_fingerprint": fingerprint, "arch": args.arch}, out / "latest.pt")
            save_state()

    torch.save({"policy": policy.state_dict(), "obs_dim": env.obs_dim, "update": update, "obs_fingerprint": fingerprint, "arch": args.arch}, out / "latest.pt")
    save_state()
    if env_steps < args.max_env_steps:
        log.close()
        print(f"stopped at this job's time budget: update {update}, {env_steps:,} of {args.max_env_steps:,.0f} env steps; run again with --resume", flush=True)
        return
    final = evaluate(env, policy, device, eval_steps, 10_000, eval_names)
    final_greedy = evaluate(env, policy, device, eval_steps, 10_000, eval_names, greedy=True)
    print(f"FINISHED trained policy ({update} updates, {env_steps:,} env steps): sampled {final} greedy {final_greedy}", flush=True)
    row = {"update": update, "env_steps": env_steps, "final_eval": final, "final_eval_greedy": final_greedy, "baseline_eval": baseline}
    log.write(json.dumps(row) + "\n")
    log.close()


if __name__ == "__main__":
    main()
