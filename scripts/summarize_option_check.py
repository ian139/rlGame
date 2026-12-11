#!/usr/bin/env python3
"""One-line summary of `scripts/check_option_agent.sh` results for each run directory given.

Strict seat-neutral score: (agent's wins in the ego seat + the opponent's losses in the ego
seat against the agent) / 2; a timeout is a win for neither side.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def h2h(run: Path, tag: str) -> dict[str, float]:
    ego = {r["opponent"].split("/")[-1]: r for r in json.loads((run / f"h2h_ego_final{tag}.json").read_text())}
    opp = {r["ego"]: r for r in json.loads((run / f"h2h_opp_final{tag}.json").read_text())}
    return {x: 50 * (ego[x]["win_rate_scenario_mean"] + opp[x]["loss_rate_scenario_mean"]) for x in ("scripted_v4", "scripted_v4_hold", "scripted_v5") if x in ego and x in opp}


def search(run: Path, name: str) -> dict[str, tuple[float, float]]:
    rows = json.loads((run / f"{name}.json").read_text())["closed_loop"]
    return {k.split("/")[-1]: (100 * r["win_rate"], 100 * r["timeout_rate"]) for k, r in rows.items()}


def acceptance(run: Path) -> str:
    text = (run / "acceptance_final.log").read_text()
    return f"{text.count('PASS')} pass, {text.count('FAIL')} fail" + ("" if "FAIL" not in text else ": " + "; ".join(re.findall(r"FAIL (\w+)\s+([\d.]+)", text)[0]))


for arg in sys.argv[1:]:
    run = Path(arg)
    g, s = h2h(run, ""), h2h(run, "_sampled")
    chk, held = search(run, "search_check"), search(run, "search_heldout")
    print(
        f"{run.name}: vs v4 {g['scripted_v4']:.1f} ({s['scripted_v4']:.1f} sampled); vs holder {g['scripted_v4_hold']:.1f} ({s['scripted_v4_hold']:.1f}); "
        + (f"vs v5 {g['scripted_v5']:.1f} ({s['scripted_v5']:.1f}); " if "scripted_v5" in g else "")
        + f"movement check {chk['greedy'][0]:.1f}% wins / {chk['greedy'][1]:.1f}% timeouts ({chk['sampled'][0]:.1f} / {chk['sampled'][1]:.1f}); "
        f"held-out search {held['greedy'][0]:.1f} / {held['greedy'][1]:.1f} ({held['sampled'][0]:.1f} / {held['sampled'][1]:.1f}); acceptance {acceptance(run)}"
    )
