"""Side-by-side GT vs predicted crosshair, enemy box, and button overlay MP4 export."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cs2rl.data.parquet_trajectory import _P_IDX, EvalRoundData
from cs2rl.data.schema import BUTTON_NAMES, NUM_BUTTONS
from cs2rl.eval.offline_action import ActionPrediction, normalize_prediction


def _even_dim(val: int) -> int:
    v = max(2, int(val))
    return v if (v % 2 == 0) else (v + 1)


def _extract_camera_intrinsics(camera: np.ndarray | None) -> tuple[float, float] | None:
    if camera is None:
        return None
    arr = np.asarray(camera, dtype=np.float64)
    if arr.shape == (2, 4, 4):
        proj = arr[1]
    elif arr.shape == (4, 4):
        proj = arr
    else:
        return None

    if not np.isfinite(proj).all():
        return None
    if abs(float(np.linalg.det(proj))) < 1e-12:
        return None
    if np.allclose(proj, np.eye(4), atol=1e-6):
        return None

    fx = abs(float(proj[0, 0]))
    fy = abs(float(proj[1, 1]))
    if not (0.1 <= fx <= 20.0 and 0.1 <= fy <= 20.0):
        return None
    return fx, fy


def project_aim_delta(
    delta_pitch: float,
    delta_yaw: float,
    *,
    is_scoped: bool = False,
    camera: np.ndarray | None = None,
    default_fx: float = 0.75,
    default_fy: float = 1.3333334,
    scoped_fx: float = 2.0606,
    scoped_fy: float = 3.6633,
) -> tuple[float, float] | None:
    """Project `(delta_pitch, delta_yaw)` in degrees onto normalized `[0, 1]^2` screen coordinates.

    Matches `offline_action.py` Damage/Kill Slice projection (`default_fx=0.75, default_fy=1.3333334`,
    `scoped_fx=2.0606, scoped_fy=3.6633`), or valid camera projection intrinsics when provided.
    """
    dp = float(delta_pitch)
    dy = float(delta_yaw)
    if not (math.isfinite(dp) and math.isfinite(dy)):
        return None
    if abs(dp) >= 89.0 or abs(dy) >= 89.0:
        return None

    cam_intr = _extract_camera_intrinsics(camera)
    if cam_intr is not None:
        fx, fy = cam_intr
    else:
        fx = float(scoped_fx) if is_scoped else float(default_fx)
        fy = float(scoped_fy) if is_scoped else float(default_fy)

    dx_ndc = fx * math.tan(-math.radians(dy))
    dy_ndc = fy * math.tan(math.radians(dp))
    x_pred = 0.5 + 0.5 * dx_ndc
    y_pred = 0.5 + 0.5 * dy_ndc
    return float(x_pred), float(y_pred)


def _normalize_rgb_to_pil(
    rgb_frame: np.ndarray,
    *,
    panel_width: int | None = None,
    panel_height: int | None = None,
) -> tuple[Image.Image, int, int]:
    arr = np.asarray(rgb_frame)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D RGB frame (3, H, W) or (H, W, 3), got {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        hwc = np.transpose(arr, (1, 2, 0))
    elif arr.shape[-1] == 3:
        hwc = arr
    else:
        raise ValueError(f"Expected channel dimension 3 in shape {arr.shape}")

    if hwc.dtype != np.uint8:
        hwc_f = np.nan_to_num(hwc.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if hwc_f.size > 0 and float(np.max(hwc_f)) <= 1.0:
            hwc_f = hwc_f * 255.0
        hwc = np.clip(np.rint(hwc_f), 0.0, 255.0).astype(np.uint8)

    src_h, src_w = int(hwc.shape[0]), int(hwc.shape[1])
    target_w = _even_dim(panel_width if panel_width is not None else src_w)
    target_h = _even_dim(panel_height if panel_height is not None else src_h)

    img = Image.fromarray(np.ascontiguousarray(hwc), mode="RGB")
    if (src_w, src_h) != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    return img, target_w, target_h


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str,
    width: int = 2,
    dash: int = 6,
) -> None:
    for x in range(x1, x2, dash * 2):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=width)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=width)
    for y in range(y1, y2, dash * 2):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=width)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=width)


def _draw_enemy_boxes(
    draw: ImageDraw.ImageDraw,
    panel_w: int,
    panel_h: int,
    enemy_boxes: np.ndarray | None,
    enemy_box_valid: np.ndarray | None,
    is_enemy: np.ndarray | None,
    enemy_visible: np.ndarray | bool | None,
) -> None:
    if enemy_boxes is None or enemy_box_valid is None:
        return

    boxes = np.asarray(enemy_boxes, dtype=np.float32)
    bvalid = np.asarray(enemy_box_valid, dtype=bool).reshape(-1)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or len(bvalid) != boxes.shape[0]:
        return

    if is_enemy is not None:
        enemy_mask = np.asarray(is_enemy, dtype=bool).reshape(-1)
        if len(enemy_mask) == len(bvalid):
            bvalid = bvalid & enemy_mask

    per_box_vis: np.ndarray | None = None
    scalar_vis = True
    if enemy_visible is not None:
        ev_arr = np.asarray(enemy_visible, dtype=bool)
        if ev_arr.ndim == 0:
            scalar_vis = bool(ev_arr.item())
        elif ev_arr.reshape(-1).shape[0] == len(bvalid):
            per_box_vis = ev_arr.reshape(-1)

    for idx in np.flatnonzero(bvalid):
        x1_n, y1_n, x2_n, y2_n = (float(v) for v in boxes[idx])
        if not (math.isfinite(x1_n) and math.isfinite(y1_n) and math.isfinite(x2_n) and math.isfinite(y2_n)):
            continue
        px1 = max(0, min(panel_w - 1, int(round(min(x1_n, x2_n) * panel_w))))
        py1 = max(0, min(panel_h - 1, int(round(min(y1_n, y2_n) * panel_h))))
        px2 = max(0, min(panel_w - 1, int(round(max(x1_n, x2_n) * panel_w))))
        py2 = max(0, min(panel_h - 1, int(round(max(y1_n, y2_n) * panel_h))))
        if px2 <= px1 or py2 <= py1:
            continue

        is_vis = bool(per_box_vis[idx]) if per_box_vis is not None else scalar_vis
        if is_vis:
            draw.rectangle([px1, py1, px2, py2], outline="#FF3333", width=2)
        else:
            _draw_dashed_rect(draw, px1, py1, px2, py2, color="#FFA500", width=2)


def _draw_crosshair_and_aim(
    draw: ImageDraw.ImageDraw,
    panel_w: int,
    panel_h: int,
    delta_pitch: float,
    delta_yaw: float,
    *,
    color: str,
    is_scoped: bool,
    camera: np.ndarray | None,
) -> None:
    cx = panel_w * 0.5
    cy = panel_h * 0.5
    cx_i = int(round(cx))
    cy_i = int(round(cy))
    r_c = 5
    draw.line([(cx_i - r_c, cy_i), (cx_i + r_c, cy_i)], fill="#FFFFFF", width=1)
    draw.line([(cx_i, cy_i - r_c), (cx_i, cy_i + r_c)], fill="#FFFFFF", width=1)

    proj = project_aim_delta(delta_pitch, delta_yaw, is_scoped=is_scoped, camera=camera)
    if proj is None:
        return

    px_raw = proj[0] * panel_w
    py_raw = proj[1] * panel_h
    clamped = not (0.0 <= px_raw <= panel_w - 1 and 0.0 <= py_raw <= panel_h - 1)
    px = max(4, min(panel_w - 5, int(round(px_raw))))
    py = max(4, min(panel_h - 5, int(round(py_raw))))

    draw.line([(cx_i, cy_i), (px, py)], fill=color, width=2)
    r = 6
    draw.ellipse([px - r, py - r, px + r, py + r], outline=color, width=2)
    draw.line([(px - r - 3, py), (px + r + 3, py)], fill=color, width=1)
    draw.line([(px, py - r - 3), (px, py + r + 3)], fill=color, width=1)
    if clamped:
        draw.rectangle([px - 2, py - 2, px + 2, py + 2], fill="#FFFF00")


def _active_button_names(buttons: np.ndarray, threshold: float) -> list[str]:
    arr = np.asarray(buttons, dtype=np.float32).reshape(-1)
    active: list[str] = []
    for i, name in enumerate(BUTTON_NAMES):
        if i < len(arr) and float(arr[i]) >= threshold:
            active.append(name)
    return active


def _draw_panel_overlays(
    panel: Image.Image,
    *,
    label: str,
    delta_pitch: float,
    delta_yaw: float,
    buttons: np.ndarray,
    button_threshold: float,
    crosshair_color: str,
    enemy_boxes: np.ndarray | None,
    enemy_box_valid: np.ndarray | None,
    is_enemy: np.ndarray | None,
    enemy_visible: np.ndarray | bool | None,
    is_scoped: bool,
    camera: np.ndarray | None,
    tick: int | None,
    frame_idx: int | None,
    player_id: int | None,
    valid_frame: bool,
    alive: bool,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> Image.Image:
    w, h = panel.size
    draw = ImageDraw.Draw(panel)

    _draw_enemy_boxes(
        draw,
        w,
        h,
        enemy_boxes=enemy_boxes,
        enemy_box_valid=enemy_box_valid,
        is_enemy=is_enemy,
        enemy_visible=enemy_visible,
    )
    _draw_crosshair_and_aim(
        draw,
        w,
        h,
        delta_pitch,
        delta_yaw,
        color=crosshair_color,
        is_scoped=is_scoped,
        camera=camera,
    )

    # Top header banner
    draw.rectangle([0, 0, w - 1, 18], fill="#111111")
    meta_parts = [label, f"dp={delta_pitch:+.2f}", f"dy={delta_yaw:+.2f}"]
    if tick is not None:
        meta_parts.append(f"t={tick}")
    if frame_idx is not None:
        meta_parts.append(f"f={frame_idx}")
    if player_id is not None:
        meta_parts.append(f"p={player_id}")
    if is_scoped:
        meta_parts.append("SCOPE")
    draw.text((4, 3), " | ".join(meta_parts), fill=crosshair_color, font=font)

    # Dead / invalid frame badge
    if (not valid_frame) or (not alive):
        badge = "DEAD / INVALID" if not alive else "INVALID FRAME"
        bw = min(w - 8, 120)
        draw.rectangle([4, 22, 4 + bw, 38], fill="#660000", outline="#FF4444")
        draw.text((8, 24), badge, fill="#FFFFFF", font=font)

    # Active buttons footer
    active_btns = _active_button_names(buttons, button_threshold)
    btn_text = "BTN: " + (", ".join(active_btns) if active_btns else "none")
    draw.rectangle([0, max(0, h - 18), w - 1, h - 1], fill="#111111")
    draw.text((4, max(0, h - 15)), btn_text, fill="#EEEEEE", font=font)
    return panel


def render_side_by_side_frame(
    rgb_frame: np.ndarray,
    *,
    gt_delta_pitch: float,
    gt_delta_yaw: float,
    gt_buttons: np.ndarray,
    pred_delta_pitch: float,
    pred_delta_yaw: float,
    pred_buttons: np.ndarray,
    enemy_boxes: np.ndarray | None = None,
    enemy_box_valid: np.ndarray | None = None,
    is_enemy: np.ndarray | None = None,
    enemy_visible: np.ndarray | bool | None = None,
    is_scoped: bool = False,
    camera: np.ndarray | None = None,
    button_threshold: float = 0.5,
    tick: int | None = None,
    frame_idx: int | None = None,
    player_id: int | None = None,
    valid_frame: bool = True,
    alive: bool = True,
    panel_width: int | None = None,
    panel_height: int | None = None,
) -> Image.Image:
    """Render one side-by-side `(2 * panel_w, panel_h)` RGB frame comparing GT vs predicted action."""
    base_img, panel_w, panel_h = _normalize_rgb_to_pil(
        rgb_frame,
        panel_width=panel_width,
        panel_height=panel_height,
    )
    font = ImageFont.load_default()

    left_panel = _draw_panel_overlays(
        base_img.copy(),
        label="GT",
        delta_pitch=float(gt_delta_pitch),
        delta_yaw=float(gt_delta_yaw),
        buttons=np.asarray(gt_buttons, dtype=np.float32),
        button_threshold=0.5,
        crosshair_color="#00FF66",
        enemy_boxes=enemy_boxes,
        enemy_box_valid=enemy_box_valid,
        is_enemy=is_enemy,
        enemy_visible=enemy_visible,
        is_scoped=bool(is_scoped),
        camera=camera,
        tick=tick,
        frame_idx=frame_idx,
        player_id=player_id,
        valid_frame=bool(valid_frame),
        alive=bool(alive),
        font=font,
    )
    right_panel = _draw_panel_overlays(
        base_img.copy(),
        label="PRED",
        delta_pitch=float(pred_delta_pitch),
        delta_yaw=float(pred_delta_yaw),
        buttons=np.asarray(pred_buttons, dtype=np.float32),
        button_threshold=float(button_threshold),
        crosshair_color="#00E5FF",
        enemy_boxes=enemy_boxes,
        enemy_box_valid=enemy_box_valid,
        is_enemy=is_enemy,
        enemy_visible=enemy_visible,
        is_scoped=bool(is_scoped),
        camera=camera,
        tick=tick,
        frame_idx=frame_idx,
        player_id=player_id,
        valid_frame=bool(valid_frame),
        alive=bool(alive),
        font=font,
    )

    canvas = Image.new("RGB", (panel_w * 2, panel_h))
    canvas.paste(left_panel, (0, 0))
    canvas.paste(right_panel, (panel_w, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(panel_w, 0), (panel_w, panel_h - 1)], fill="#888888", width=1)
    return canvas


def export_side_by_side_mp4(
    rgb_frames: np.ndarray,
    out_path: str | Path,
    *,
    gt_delta_pitch: np.ndarray,
    gt_delta_yaw: np.ndarray,
    gt_buttons: np.ndarray,
    pred_delta_pitch: np.ndarray,
    pred_delta_yaw: np.ndarray,
    pred_buttons: np.ndarray,
    enemy_boxes: np.ndarray | None = None,
    enemy_box_valid: np.ndarray | None = None,
    is_enemy: np.ndarray | None = None,
    enemy_visible: np.ndarray | None = None,
    is_scoped: np.ndarray | None = None,
    cameras: np.ndarray | None = None,
    valid_frames: np.ndarray | None = None,
    alive: np.ndarray | None = None,
    ticks: np.ndarray | None = None,
    player_id: int | None = None,
    fps: int = 16,
    crf: int = 24,
    preset: str = "fast",
    button_threshold: float = 0.5,
    panel_width: int | None = None,
    panel_height: int | None = None,
) -> Path:
    """Export side-by-side GT vs predicted overlay sequence to H.264 `yuv420p` MP4 atomically."""
    frames_arr = np.asarray(rgb_frames)
    if frames_arr.ndim != 4:
        raise ValueError(f"Expected 4D rgb_frames (T, 3, H, W) or (T, H, W, 3), got {frames_arr.shape}")
    t_len = int(frames_arr.shape[0])
    if t_len <= 0:
        raise ValueError(f"Expected T >= 1 frames to export MP4, got {t_len}")

    gt_dp = np.asarray(gt_delta_pitch, dtype=np.float32)
    gt_dy = np.asarray(gt_delta_yaw, dtype=np.float32)
    gt_btn = np.asarray(gt_buttons, dtype=np.float32)
    pr_dp = np.asarray(pred_delta_pitch, dtype=np.float32)
    pr_dy = np.asarray(pred_delta_yaw, dtype=np.float32)
    pr_btn = np.asarray(pred_buttons, dtype=np.float32)

    for arr_name, arr in (
        ("gt_delta_pitch", gt_dp),
        ("gt_delta_yaw", gt_dy),
        ("gt_buttons", gt_btn),
        ("pred_delta_pitch", pr_dp),
        ("pred_delta_yaw", pr_dy),
        ("pred_buttons", pr_btn),
    ):
        if int(arr.shape[0]) != t_len:
            raise ValueError(f"{arr_name} length {arr.shape[0]} != rgb_frames length {t_len}")

    first_img = render_side_by_side_frame(
        frames_arr[0],
        gt_delta_pitch=float(gt_dp[0]),
        gt_delta_yaw=float(gt_dy[0]),
        gt_buttons=gt_btn[0],
        pred_delta_pitch=float(pr_dp[0]),
        pred_delta_yaw=float(pr_dy[0]),
        pred_buttons=pr_btn[0],
        enemy_boxes=enemy_boxes[0] if enemy_boxes is not None else None,
        enemy_box_valid=enemy_box_valid[0] if enemy_box_valid is not None else None,
        is_enemy=is_enemy[0] if is_enemy is not None else None,
        enemy_visible=enemy_visible[0] if enemy_visible is not None else None,
        is_scoped=bool(is_scoped[0]) if is_scoped is not None else False,
        camera=cameras[0] if cameras is not None else None,
        button_threshold=button_threshold,
        tick=int(ticks[0]) if ticks is not None else None,
        frame_idx=0,
        player_id=player_id,
        valid_frame=bool(valid_frames[0]) if valid_frames is not None else True,
        alive=bool(alive[0]) if alive is not None else True,
        panel_width=panel_width,
        panel_height=panel_height,
    )
    out_w, out_h = first_img.size

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}.mp4")
    gop = max(1, min(16, t_len))
    try:
        with av.open(str(tmp), mode="w") as container:
            stream = container.add_stream("libx264", rate=int(fps))
            stream.width = int(out_w)
            stream.height = int(out_h)
            stream.pix_fmt = "yuv420p"
            stream.options = {
                "crf": str(int(crf)),
                "preset": str(preset),
                "g": str(gop),
                "keyint_min": str(gop),
                "sc_threshold": "0",
            }
            for t_i in range(t_len):
                if t_i == 0:
                    img = first_img
                else:
                    img = render_side_by_side_frame(
                        frames_arr[t_i],
                        gt_delta_pitch=float(gt_dp[t_i]),
                        gt_delta_yaw=float(gt_dy[t_i]),
                        gt_buttons=gt_btn[t_i],
                        pred_delta_pitch=float(pr_dp[t_i]),
                        pred_delta_yaw=float(pr_dy[t_i]),
                        pred_buttons=pr_btn[t_i],
                        enemy_boxes=enemy_boxes[t_i] if enemy_boxes is not None else None,
                        enemy_box_valid=enemy_box_valid[t_i] if enemy_box_valid is not None else None,
                        is_enemy=is_enemy[t_i] if is_enemy is not None else None,
                        enemy_visible=enemy_visible[t_i] if enemy_visible is not None else None,
                        is_scoped=bool(is_scoped[t_i]) if is_scoped is not None else False,
                        camera=cameras[t_i] if cameras is not None else None,
                        button_threshold=button_threshold,
                        tick=int(ticks[t_i]) if ticks is not None else None,
                        frame_idx=t_i,
                        player_id=player_id,
                        valid_frame=bool(valid_frames[t_i]) if valid_frames is not None else True,
                        alive=bool(alive[t_i]) if alive is not None else True,
                        panel_width=panel_width,
                        panel_height=panel_height,
                    )
                frame = av.VideoFrame.from_ndarray(np.asarray(img, dtype=np.uint8), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        os.replace(tmp, out)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    return out


def select_highlight_pov(er: EvalRoundData) -> int:
    """Pick the canonical POV `(0..9)` with most visible-enemy frames, else most alive frames."""
    valid_alive = er.player_alive & (er.player_slot >= 0) & (er.player_slot < 5)
    vis_scores = (valid_alive & er.enemy_visible).sum(axis=0)
    if int(vis_scores.max()) > 0:
        return int(np.argmax(vis_scores))
    alive_scores = valid_alive.sum(axis=0)
    if int(alive_scores.max()) > 0:
        return int(np.argmax(alive_scores))
    return 0


def export_eval_round_overlay(
    er: EvalRoundData,
    rgb_vtchw: np.ndarray,
    pred: ActionPrediction | dict[str, Any],
    out_path: str | Path,
    *,
    player_id: int | None = None,
    cameras_vtk: np.ndarray | None = None,
    start_step: int = 0,
    max_frames: int = 128,
    fps: int = 16,
    crf: int = 24,
    preset: str = "fast",
    button_threshold: float = 0.5,
    panel_width: int | None = None,
    panel_height: int | None = None,
) -> Path:
    """Export an `EvalRoundData` round overlay MP4 comparing GT vs predicted actions."""
    k_len = len(er.ticks)
    if k_len == 0:
        raise ValueError(f"Cannot export overlay for empty EvalRoundData {er.match_id} r={er.round_idx}")

    pid = select_highlight_pov(er) if player_id is None else int(player_id)
    if not (0 <= pid < 10):
        raise ValueError(f"Expected player_id in [0, 9], got {pid}")

    norm_pred = normalize_prediction(pred)
    assert norm_pred.delta_pitch is not None
    assert norm_pred.delta_yaw is not None
    assert norm_pred.button_probs is not None

    s0 = max(0, int(start_step))
    s1 = min(k_len, s0 + max(1, int(max_frames)))
    if s0 >= s1:
        raise ValueError(f"Empty frame slice [{s0}:{s1}] for K={k_len}")

    rgb_arr = np.asarray(rgb_vtchw)
    if rgb_arr.ndim == 5:
        rgb_seq = rgb_arr[pid, s0:s1]
    elif rgb_arr.ndim == 4:
        rgb_seq = rgb_arr[s0:s1]
    else:
        raise ValueError(f"Expected 5D (V, K, 3, H, W) or 4D (K, 3, H, W) rgb, got {rgb_arr.shape}")

    gt_dp = np.zeros(k_len, dtype=np.float32)
    gt_dy = np.zeros(k_len, dtype=np.float32)
    gt_btn = np.zeros((k_len, NUM_BUTTONS), dtype=np.float32)
    is_scoped = np.zeros(k_len, dtype=bool)
    valid_alive = er.player_alive[:, pid] & (er.player_slot[:, pid] >= 0) & (er.player_slot[:, pid] < 5)

    idx_scoped = _P_IDX["is_scoped"]
    for k in range(k_len):
        slot = int(er.player_slot[k, pid])
        if 0 <= slot < 5:
            is_ct = bool(er.player_is_ct[k, pid])
            act_src = er.ct_actions if is_ct else er.t_actions
            gt_dp[k] = float(act_src["delta_pitch"][k, slot])
            gt_dy[k] = float(act_src["delta_yaw"][k, slot])
            gt_btn[k] = act_src["buttons"][k, slot]
            if bool(er.player_alive[k, pid]):
                feats = er.ct_features_norm if is_ct else er.t_features_norm
                is_scoped[k] = bool(feats[k, slot, idx_scoped] > 0.5)

    cams_seq: np.ndarray | None = None
    if cameras_vtk is not None:
        cam_arr = np.asarray(cameras_vtk)
        if cam_arr.ndim == 5:
            cams_seq = cam_arr[pid, s0:s1]
        elif cam_arr.ndim == 4:
            cams_seq = cam_arr[s0:s1]

    return export_side_by_side_mp4(
        rgb_seq,
        out_path,
        gt_delta_pitch=gt_dp[s0:s1],
        gt_delta_yaw=gt_dy[s0:s1],
        gt_buttons=gt_btn[s0:s1],
        pred_delta_pitch=norm_pred.delta_pitch[pid, s0:s1],
        pred_delta_yaw=norm_pred.delta_yaw[pid, s0:s1],
        pred_buttons=norm_pred.button_probs[pid, s0:s1],
        enemy_boxes=er.enemy_boxes[s0:s1, pid],
        enemy_box_valid=er.enemy_box_valid[s0:s1, pid],
        is_enemy=None,
        enemy_visible=er.enemy_visible[s0:s1, pid],
        is_scoped=is_scoped[s0:s1],
        cameras=cams_seq,
        valid_frames=valid_alive[s0:s1],
        alive=er.player_alive[s0:s1, pid],
        ticks=er.ticks[s0:s1],
        player_id=pid,
        fps=fps,
        crf=crf,
        preset=preset,
        button_threshold=button_threshold,
        panel_width=panel_width,
        panel_height=panel_height,
    )


__all__ = [
    "export_eval_round_overlay",
    "export_side_by_side_mp4",
    "project_aim_delta",
    "render_side_by_side_frame",
    "select_highlight_pov",
]
