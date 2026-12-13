"""Whole-episode live game logs for the offline closed loop (stage 4 of eyes + brain).

Spec: Data thread, confirmed by the Sim thread against what the core reads (2026-12-12). Replaying
perception -> `PerceivedObsBridge.observe_perceived` -> brain on recorded live frames needs the full
game vector every step from the episode's first step (last-seen memory, the nav goal and the option
state build up over the episode), which the 16-frame DAgger chunks do not carry.

One episode = `<root>/<worker>/ep_<n>.jsonl.gz` (+ `ep_<n>.mp4` with `video`):
- line 1, header: `episode`, `worker`, `tag` (set by the caller, e.g. the eval_ab arm), `map_name`, `scenario_name`, `scenario` (the `CombatScenario`
  as a dict: spawns, ego team, step limit, bomb carrier), `ego_slot`, `max_steps`, `participants`
  (the live slots in the episode, for `PerceivedObsBridge`'s slot mapping), `fps`, `video`;
- one line per step: `step` (0 = the reset observation), `new_episode`, `frame` (frame index in the
  mp4 = the step), `wall_ts`, `cmd` (the action applied before this frame: delta pitch / yaw in
  degrees, + down / + left, buttons, weapon class), `render_angles` (pitch, yaw the frame was rendered
  with: the previous snapshot's ego angles plus `cmd`'s turn; at step 0 the snapshot's own), and
  `snapshot` (`LiveServerSnapshot` as a dict: every player's state, `spotted_by_slots`, scope, the
  bomb, events);
- last line, footer: `end` with the step count and the env's episode summary.

`read_episode` returns the header, the steps with `snapshot` rebuilt as `LiveServerSnapshot`, and the
footer. The bomb's radar visibility for the ego is not in the snapshot (the core reads 0 for it).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import re
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.live.protocol import LivePlayerState, LiveServerSnapshot


def _jsonable(x: Any) -> Any:
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def snapshot_from_dict(d: Mapping[str, Any]) -> LiveServerSnapshot:
    """Inverse of the logged `snapshot` dict."""
    tuple_fields = {f.name for f in dataclasses.fields(LivePlayerState) if "tuple" in str(f.type)}
    players = tuple(LivePlayerState(**{k: (tuple(v) if k in tuple_fields else v) for k, v in p.items()}) for p in d["players"])
    rest = {k: v for k, v in d.items() if k != "players"}
    rest["bomb_pos"] = tuple(rest.get("bomb_pos", (0.0, 0.0, 0.0)))
    rest["events"] = tuple(rest.get("events", ()))
    return LiveServerSnapshot(players=players, **rest)


class EpisodeLogWriter:
    """Writes one worker's episodes. `begin` at reset, `step` after every capture (and once for the
    reset observation), `end` when the episode terminates or truncates."""

    def __init__(self, root: str | Path, worker: str, *, video: bool = True, fps: int = 16, crf: int = 18) -> None:
        self.worker = re.sub(r"[^A-Za-z0-9_.-]+", "_", worker).strip("_") or "worker"
        self.dir = Path(root) / self.worker
        self.dir.mkdir(parents=True, exist_ok=True)
        self.video, self.fps, self.crf = bool(video), int(fps), int(crf)
        self._n = len(list(self.dir.glob("ep_*.jsonl.gz")))
        self._f = None
        self._av = None
        self._stream = None
        self._steps = 0
        self._prev_angles: tuple[float, float] | None = None
        self._ego_slot = -1
        self.tag: str | None = None

    @property
    def open(self) -> bool:
        return self._f is not None

    def begin(self, *, snapshot: LiveServerSnapshot, ego_slot: int, max_steps: int, scenario: Any | None,
              participants: Sequence[int] | None = None) -> None:  # fmt: skip
        if self.open:
            self.end({"aborted": "new episode before end"})
        stem = self.dir / f"ep_{self._n:06d}"
        self._n += 1
        self._f = gzip.open(f"{stem}.jsonl.gz", "wt", encoding="utf-8")
        if participants is None:
            participants = [p.slot for p in snapshot.players if p.team_num in (2, 3)]
        self._ego_slot = int(ego_slot)
        self._steps = 0
        self._prev_angles = None
        header = {
            "episode": stem.name, "worker": self.worker, "tag": self.tag, "map_name": snapshot.map_name,
            "scenario_name": getattr(scenario, "name", None) or snapshot.scenario_name,
            "scenario": _jsonable(scenario) if scenario is not None else None,
            "ego_slot": self._ego_slot, "max_steps": int(max_steps), "participants": [int(s) for s in participants],
            "fps": self.fps, "video": f"{stem.name}.mp4" if self.video else None,
        }  # fmt: skip
        self._write(header)
        if self.video:
            import av

            self._av = av.open(f"{stem}.mp4", mode="w")

    def step(self, *, snapshot: LiveServerSnapshot, rgb: np.ndarray | None, new_episode: bool,
             cmd: Mapping[str, Any] | None = None) -> None:  # fmt: skip
        if not self.open:
            return
        ego = next((p for p in snapshot.players if p.slot == self._ego_slot), None)
        if self._prev_angles is not None and cmd is not None:
            render = (self._prev_angles[0] + float(cmd["delta_pitch"]), self._prev_angles[1] + float(cmd["delta_yaw"]))
        else:
            render = (float(ego.pitch), float(ego.yaw)) if ego is not None else (0.0, 0.0)
        if ego is not None:
            self._prev_angles = (float(ego.pitch), float(ego.yaw))
        frame = None
        if self._av is not None and rgb is not None:
            frame = self._encode(np.ascontiguousarray(rgb, dtype=np.uint8))
        self._write({"step": self._steps, "new_episode": bool(new_episode), "frame": frame, "wall_ts": time.time(),
                     "cmd": _jsonable(cmd) if cmd is not None else None, "render_angles": list(render),
                     "snapshot": _jsonable(snapshot)})  # fmt: skip
        self._steps += 1

    def end(self, summary: Mapping[str, Any] | None = None) -> None:
        if not self.open:
            return
        self._write({"end": True, "steps": self._steps, "summary": _jsonable(summary or {})})
        self._f.close()
        self._f = None
        if self._av is not None:
            if self._stream is not None:
                for pkt in self._stream.encode():
                    self._av.mux(pkt)
            self._av.close()
            self._av = None
            self._stream = None

    def _encode(self, rgb: np.ndarray) -> int:
        import av

        if self._stream is None:
            s = self._av.add_stream("libx264", rate=self.fps)
            s.width, s.height = rgb.shape[1] - rgb.shape[1] % 2, rgb.shape[0] - rgb.shape[0] % 2
            s.pix_fmt = "yuv420p"
            s.time_base = Fraction(1, self.fps)
            s.options = {"crf": str(self.crf)}
            self._stream = s
            self._frames = 0
        img = rgb[: self._stream.height, : self._stream.width]
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")
        vf.pts = self._frames
        for pkt in self._stream.encode(vf):
            self._av.mux(pkt)
        self._frames += 1
        return self._frames - 1

    def _write(self, rec: Mapping[str, Any]) -> None:
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def read_episode(path: str | Path) -> tuple[dict, list[dict], dict | None]:
    """`(header, steps, footer)` of a logged episode; each step's `snapshot` is a `LiveServerSnapshot`."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    header, body = lines[0], lines[1:]
    footer = body.pop() if body and body[-1].get("end") else None
    for s in body:
        s["snapshot"] = snapshot_from_dict(s["snapshot"])
    return header, body, footer
