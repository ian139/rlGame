"""export_live_detections: bridge layout (yaw + left, pitch + down, distance, height, confidence), NaN padding."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location("eld", Path(__file__).resolve().parents[1] / "scripts" / "export_live_detections.py")
eld = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eld)


def test_detections_array_layout() -> None:
    # One detection at the screen centre, one left of centre and below it; a frame with none.
    d0 = {"score": np.array([0.9, 0.4]), "u": np.array([0.5, 0.25]), "v": np.array([0.5, 0.75]),
          "dist": np.array([800.0, 1500.0]), "height": np.array([-10.0, 5.0])}
    d1 = {k: np.zeros(0) for k in d0}
    a = eld.detections_array([d0, d1])
    assert a.shape == (2, 5, 5) and np.isnan(a[1]).all() and np.isnan(a[0, 2:]).all()
    assert a[0, 0].tolist() == pytest.approx([0.0, 0.0, 800.0, -10.0, 0.9], abs=1e-4)
    yaw = math.degrees(math.atan(0.5 / eld.P00))     # u = 0.25 -> left of centre -> positive yaw
    pitch = math.degrees(math.atan(0.5 / eld.P11))   # v = 0.75 -> below centre -> positive pitch
    assert a[0, 1].tolist() == pytest.approx([yaw, pitch, 1500.0, 5.0, 0.4], abs=1e-4)
    assert eld.P00 == pytest.approx(0.75, abs=1e-4)  # 106.26 deg horizontal FOV at 16:9
