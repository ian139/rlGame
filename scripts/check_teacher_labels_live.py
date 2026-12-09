"""Run a sim-trained teacher over recorded live duels through the bridge and report how its
labels relate to the recorded situation.

For every recorded step the teacher sees the bridge's observation of the live snapshot and
produces the greedy label it would give a DAgger student. The report says, per label head:
- aim: when the enemy is visible, does the yaw/pitch label turn toward the enemy, and how
  much of the remaining aim error does it close;
- fire: label rate when on target (within 2 degrees), off target, and with no enemy visible;
- agreement with the recorded ego's own action on episodes where the ego was a scripted aimer;
- determinism: the same episode labelled twice gives identical labels.

Usage: python scripts/check_teacher_labels_live.py --ckpt runs/sim_teacher_v4_legal_duel/latest.pt \
           --live 'data/live_traces/trace2/duel_*.json.gz' 'data/live_traces/trace3/duel_*.json.gz'
"""

from __future__ import annotations

import argparse
import glob
import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cs2rl.live.protocol import LiveServerSnapshot
from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.bridge import LiveObsBridge

_spec = importlib.util.spec_from_file_location("train_sim_teacher", Path(__file__).with_name("train_sim_teacher.py"))
_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_trainer)


def label_episode(policy, bridge: LiveObsBridge, space: ActionSpace, d: dict, hybrid=None) -> list[dict]:
    ego = int(d["meta"]["ego_slot"])
    snaps = [d["meta"]["reset_snapshot"], *(s["snapshot"] for s in d["steps"])]
    spawn_xy = np.array([sp["pos"][:2] for sp in d["meta"]["spawns"]])
    part = [p["slot"] for p in snaps[0]["players"] if p["player_alive"] and np.min(np.hypot(*(spawn_xy - [p["pos_x"], p["pos_y"]]).T)) < 48.0]
    rows = []
    if hybrid is not None:  # the hybrid labeller keeps its own bridges and its switch
        spawns = [SimpleNamespace(pos=tuple(sp["pos"])) for sp in d["meta"]["spawns"]]
        hybrid.start_episode(0, SimpleNamespace(name=d["meta"]["scenario"], spawns=spawns, max_steps=max(len(snaps), 2)))
    for i, raw in enumerate(snaps[:-1]):  # the action recorded at step i follows snapshot i
        snap = LiveServerSnapshot.from_response({"state": raw, "events": raw["events"]})
        me = next((p for p in snap.players if p.slot == ego), None)
        if me is None or not me.player_alive:
            break
        obs = bridge.observe([snap], [ego], [i], [max(len(snaps), 2)], [i == 0], [part])
        if hybrid is not None:
            act = hybrid.act(0, snap, ego)
            pitch, yaw = torch.tensor([act["pitch_bin"]]), torch.tensor([act["yaw_bin"]])
            btn = torch.from_numpy(act["buttons"][list(_trainer.TRAINABLE_BUTTONS)])[None]
        else:
            with torch.no_grad():
                pitch, yaw, btn, _, _ = policy.act(torch.from_numpy(obs), greedy=True)
        foe = next((p for p in snap.players if p.slot in part and p.team_num != me.team_num and p.player_alive), None)
        row = {
            "label_dyaw": float(space.dequantize_yaw(yaw.numpy())[0]),
            "label_dpitch": float(space.dequantize_pitch(pitch.numpy())[0]),
            "label_fire": bool(btn[0, _trainer.TRAINABLE_BUTTONS.index(7)] > 0.5),
            "label_move": bool(btn[0, :4].sum() > 0),
            "rec_dyaw": float(d["steps"][i]["delta_yaw"]),
            "rec_fire": "fire" in d["steps"][i]["keys"],
            # Any enemy block flagged visible (other blocks are 20 wide: [1] is_enemy, [3] visible).
            "visible": bool(((obs[0, 24:-48].reshape(-1, 20)[:, 1] > 0.5) & (obs[0, 24:-48].reshape(-1, 20)[:, 3] > 0.5)).any()),
            "step": i,
        }
        if foe is not None:
            dx, dy = foe.pos_x - me.pos_x, foe.pos_y - me.pos_y
            dz = (foe.pos_z + 46.0 - 12.0 * foe.duck_amount) - (me.pos_z + 64.0 - 18.0 * me.duck_amount)
            row["err_yaw"] = float((np.degrees(np.arctan2(dy, dx)) - me.yaw + 180.0) % 360.0 - 180.0)
            row["err_pitch"] = float(-np.degrees(np.arctan2(dz, np.hypot(dx, dy))) - me.pitch)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--live", nargs="+", required=True)
    ap.add_argument("--hybrid", action="store_true", help="label with the hybrid: --ckpt in fights, scripted version 2 otherwise")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    paths = sorted(f for g in args.live for f in glob.glob(g))
    if not paths:
        raise SystemExit("no live episodes matched")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    players = (int(ckpt["obs_dim"]) - 24 - 48) // 20 + 1  # 24 own + 20 per other player + 48 sound
    bridge = LiveObsBridge(1, players, obs_mode="legal")
    if bridge.obs_dim != ckpt["obs_dim"]:
        raise SystemExit(f"checkpoint expects obs_dim {ckpt['obs_dim']}, a {players}-player bridge gives {bridge.obs_dim}")
    policy = _trainer.TeacherPolicy(ckpt["obs_dim"])
    policy.load_state_dict({k: v for k, v in ckpt["policy"].items() if not k.startswith("critic_net")}, strict=False)
    policy.eval()
    space = ActionSpace()
    hybrid = None
    if args.hybrid:
        from cs2rl.sim.live_teacher import HybridSimTeacherPolicy

        hybrid = HybridSimTeacherPolicy(args.ckpt, 1)
    rows, active_rows = [], []
    for k, path in enumerate(paths):
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        ep = label_episode(policy, bridge, space, d, hybrid)
        if k == 0 and ep != label_episode(policy, bridge, space, d, hybrid):
            raise SystemExit("labels are not deterministic for the same episode")
        rows += ep
        if "active" in d["meta"]["label"]:
            active_rows += ep
    vis = [r for r in rows if r["visible"] and "err_yaw" in r]
    if not rows or not vis:
        raise SystemExit("no labelled steps with a visible enemy")
    err = np.array([np.hypot(r["err_yaw"], r["err_pitch"]) for r in vis])
    after = np.array([np.hypot(r["err_yaw"] - r["label_dyaw"], r["err_pitch"] - r["label_dpitch"]) for r in vis])
    big = np.abs([r["err_yaw"] for r in vis]) > 1.0
    toward = np.sign([r["label_dyaw"] for r in vis]) == np.sign([r["err_yaw"] for r in vis])
    on = err <= 2.0
    fire = np.array([r["label_fire"] for r in vis])
    novis = [r for r in rows if not r["visible"]]
    out = {
        "episodes": len(paths),
        "steps": len(rows),
        "visible_steps": len(vis),
        "aim_error_deg_median_before_label": float(np.median(err)),
        "aim_error_deg_median_after_label": float(np.median(after)),
        "label_reduces_aim_error_rate": float((after < err)[err > 1.0].mean()) if (err > 1.0).any() else None,
        "yaw_label_turns_toward_enemy_rate": float(toward[big].mean()) if big.any() else None,
        "n_yaw_error_over_1deg": int(big.sum()),
        "fire_rate_on_target": float(fire[on].mean()) if on.any() else None,
        "n_on_target": int(on.sum()),
        "fire_rate_off_target_over_10deg": float(fire[err > 10.0].mean()) if (err > 10.0).any() else None,
        "fire_rate_no_enemy_visible": float(np.mean([r["label_fire"] for r in novis])) if novis else None,
        "n_no_enemy_visible": len(novis),
        "move_key_rate": float(np.mean([r["label_move"] for r in rows])),
    }
    act = [r for r in active_rows if r["visible"] and "err_yaw" in r]
    if act:
        out["vs_recorded_scripted_aimer"] = {
            "steps": len(act),
            "fire_agreement": float(np.mean([r["label_fire"] == r["rec_fire"] for r in act])),
            "yaw_sign_agreement_when_recorded_turn_over_0.5deg": float(
                np.mean([np.sign(r["label_dyaw"]) == np.sign(r["rec_dyaw"]) for r in act if abs(r["rec_dyaw"]) > 0.5] or [np.nan])
            ),
            "yaw_abs_diff_deg_median": float(np.median([abs(r["label_dyaw"] - r["rec_dyaw"]) for r in act])),
        }
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
