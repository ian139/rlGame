"""Bradley-Terry Elo rating engine with bootstrap 95% confidence intervals.

Fits standard 400-scale Elo ratings (`P(i beats j) = 1 / (1 + 10^((r_j - r_i) / 400))`)
via regularized maximum likelihood on pairwise head-to-head round outcomes, anchored
to a reference baseline (default `scripted_default = 1000.0`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

_ELO_SCALE = 400.0 / math.log(10.0)


@dataclass(frozen=True)
class EloRating:
    """Bradley-Terry Elo rating and 95% bootstrap confidence interval for one model."""

    model: str
    elo: float
    ci_low: float
    ci_high: float
    ci_half: float
    games: int
    wins: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fit_bt_theta(
    n: int,
    wins: np.ndarray,
    totals: np.ndarray,
    anchor_idx: int,
    *,
    prior_strength: float = 0.02,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> np.ndarray:
    """Maximize regularized Bradley-Terry log-likelihood using Newton-Raphson steps.

    Returns log-strengths `theta` with `theta[anchor_idx] == 0.0`.
    """
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    theta = np.zeros(n, dtype=np.float64)
    w_sum = wins.sum(axis=1)

    for _ in range(max_iter):
        diff = theta[:, None] - theta[None, :]
        # Clip to avoid overflow in exp
        diff = np.clip(diff, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-diff))
        np.fill_diagonal(p, 0.0)

        # Gradient of log-likelihood - (prior_strength / 2) * sum(theta^2)
        expected = (totals * p).sum(axis=1)
        grad = w_sum - expected - prior_strength * theta

        # Diagonal Hessian approximation (damped Newton / majorization)
        var = (totals * p * (1.0 - p)).sum(axis=1) + prior_strength
        step = np.clip(grad / np.maximum(var, 1e-6), -2.0, 2.0)
        theta = theta + 0.8 * step
        theta -= theta[anchor_idx]

        if float(np.max(np.abs(step))) < tol:
            break

    theta -= theta[anchor_idx]
    return theta


def compute_bradley_terry_elo(
    rounds: Sequence[Mapping[str, Any]],
    *,
    models: Sequence[str] | None = None,
    anchor: str = "scripted_default",
    anchor_elo: float = 1000.0,
    n_boot: int = 400,
    seed: int = 42,
    prior_strength: float = 0.05,
) -> dict[str, EloRating]:
    """Fit Bradley-Terry Elo ratings with bootstrap 95% CIs from head-to-head rounds.

    Each element in `rounds` must contain `t_model`, `ct_model`, and `winner` (`"T"`,
    `"CT"`, or `""`/draw), or `winner_model`.
    """
    discovered: list[str] = list(models) if models is not None else []
    seen = set(discovered)
    pairs_encoded: list[tuple[int, int, float]] = []

    def _ensure(m: str) -> int:
        if m not in seen:
            seen.add(m)
            discovered.append(m)
        return discovered.index(m)

    for r in rounds:
        tm = str(r.get("t_model") or "")
        cm = str(r.get("ct_model") or "")
        if not tm or not cm or tm == cm:
            continue
        ti = _ensure(tm)
        ci = _ensure(cm)
        winner = str(r.get("winner") or "")
        if winner == "T":
            score_t = 1.0
        elif winner == "CT":
            score_t = 0.0
        else:
            wm = str(r.get("winner_model") or "")
            if wm == tm:
                score_t = 1.0
            elif wm == cm:
                score_t = 0.0
            else:
                score_t = 0.5
        pairs_encoded.append((ti, ci, score_t))

    n = len(discovered)
    if n == 0:
        return {}

    anchor_idx = discovered.index(anchor) if anchor in discovered else 0

    wins = np.zeros((n, n), dtype=np.float64)
    totals = np.zeros((n, n), dtype=np.float64)
    games_per_model = np.zeros(n, dtype=np.int64)
    wins_per_model = np.zeros(n, dtype=np.float64)

    for ti, ci, st in pairs_encoded:
        wins[ti, ci] += st
        wins[ci, ti] += 1.0 - st
        totals[ti, ci] += 1.0
        totals[ci, ti] += 1.0
        games_per_model[ti] += 1
        games_per_model[ci] += 1
        wins_per_model[ti] += st
        wins_per_model[ci] += 1.0 - st

    theta = _fit_bt_theta(n, wins, totals, anchor_idx, prior_strength=prior_strength)
    elos = anchor_elo + _ELO_SCALE * theta

    # Bootstrap 95% confidence intervals over round outcomes
    m_rounds = len(pairs_encoded)
    if m_rounds >= 4 and n_boot > 0:
        rng = np.random.default_rng(seed)
        arr = np.asarray(pairs_encoded, dtype=np.float64)
        ti_all = arr[:, 0].astype(np.int64)
        ci_all = arr[:, 1].astype(np.int64)
        st_all = arr[:, 2]
        boot_elos = np.empty((n_boot, n), dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, m_rounds, size=m_rounds)
            bw = np.zeros((n, n), dtype=np.float64)
            bt = np.zeros((n, n), dtype=np.float64)
            np.add.at(bw, (ti_all[idx], ci_all[idx]), st_all[idx])
            np.add.at(bw, (ci_all[idx], ti_all[idx]), 1.0 - st_all[idx])
            np.add.at(bt, (ti_all[idx], ci_all[idx]), 1.0)
            np.add.at(bt, (ci_all[idx], ti_all[idx]), 1.0)
            bth = _fit_bt_theta(n, bw, bt, anchor_idx, prior_strength=prior_strength, max_iter=80)
            boot_elos[b] = anchor_elo + _ELO_SCALE * bth
        lows = np.percentile(boot_elos, 2.5, axis=0)
        highs = np.percentile(boot_elos, 97.5, axis=0)
    else:
        lows = elos.copy()
        highs = elos.copy()

    out: dict[str, EloRating] = {}
    for i, m in enumerate(discovered):
        lo = float(lows[i])
        hi = float(highs[i])
        out[m] = EloRating(
            model=m,
            elo=round(float(elos[i]), 1),
            ci_low=round(lo, 1),
            ci_high=round(hi, 1),
            ci_half=round(0.5 * (hi - lo), 1),
            games=int(games_per_model[i]),
            wins=round(float(wins_per_model[i]), 1),
        )
    return out
