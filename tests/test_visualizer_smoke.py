"""Headless smoke tests for the Fusion 360 visualizer module.

The visualizer module imports ``adsk.core`` and ``adsk.fusion`` which are only
available inside the Fusion 360 host. We stub them with MagicMocks so the
geometry-arithmetic helpers and ``draw_all_motions`` can be exercised on a
plain Python interpreter.
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fusion API stubs (installed once before importing the visualizer).
# ---------------------------------------------------------------------------


def _install_fusion_stubs():
    """Replace the adsk.* modules with picklable MagicMocks."""
    if "adsk" in sys.modules:
        return  # already installed

    adsk = MagicMock()

    class _Pt:
        def __init__(self, x, y, z):
            self.x = float(x); self.y = float(y); self.z = float(z)

        @staticmethod
        def create(x, y, z):
            return _Pt(x, y, z)

    class _Color:
        def __init__(self, r, g, b, a):
            self.r, self.g, self.b, self.a = r, g, b, a

        @staticmethod
        def create(r, g, b, a):
            return _Color(r, g, b, a)

    class _ObjColl:
        def __init__(self):
            self._items = []

        @property
        def count(self):
            return len(self._items)

        def add(self, p):
            self._items.append(p)

        @staticmethod
        def create():
            return _ObjColl()

    adsk.core.Point3D = _Pt
    adsk.core.Color = _Color
    adsk.core.ObjectCollection = _ObjColl
    adsk.fusion = MagicMock()

    sys.modules["adsk"] = adsk
    sys.modules["adsk.core"] = adsk.core
    sys.modules["adsk.fusion"] = adsk.fusion


_install_fusion_stubs()


def _add_addin_path():
    import os
    addin = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "fusion360_addin",
        "KstAnalysis",
    )
    if addin not in sys.path:
        sys.path.insert(0, addin)


_add_addin_path()
import visualizer  # noqa: E402


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _fake_app_with_capturing_group():
    """Build a fake Application whose customGraphicsGroups records draw calls."""
    drawn = []

    class _Grp:
        def __init__(self, gid):
            self.id = gid

        def addLines(self, points):
            line = MagicMock()
            drawn.append({"id": self.id, "points": list(points._items)})
            return line

    class _GroupColl:
        def __init__(self):
            self._items = []

        @property
        def count(self):
            return len(self._items)

        def item(self, i):
            return self._items[i]

        def add(self):
            grp = _Grp("__pending__")
            self._items.append(grp)
            return grp

    class _Root:
        def __init__(self):
            self.customGraphicsGroups = _GroupColl()

    class _Design:
        def __init__(self):
            self.rootComponent = _Root()

        @staticmethod
        def cast(_obj):
            return _design_singleton

    _design_singleton = _Design()

    class _App:
        def __init__(self):
            self.activeProduct = _design_singleton

    # Patch design.cast to return the singleton.
    import adsk.fusion as _fusion_mod
    _fusion_mod.Design = _Design

    return _App(), drawn


def _make_synthetic_result(n_motions=5, n_constraints=3, weakest_idx=0):
    """Build a SimpleNamespace mimicking DetailedAnalysisResult."""
    rng = np.random.default_rng(42)
    Ri = rng.uniform(0.1, 10.0, size=(n_motions, n_constraints))
    # Make weakest_idx have the highest rowsum (= weakest motion).
    Ri[weakest_idx] += 100.0
    mot_all = np.zeros((n_motions, 10))
    for i in range(n_motions):
        # Pure translation: mu = unit vector, h = inf.
        mot_all[i, 3:6] = [1.0, 0.0, 0.0]
        mot_all[i, 6:9] = [0.0, 0.0, float(i)]
        mot_all[i, 9] = float("inf")
    return SimpleNamespace(Ri=Ri, mot_all=mot_all)


def test_draw_all_motions_threshold_zero_renders_all():
    app, drawn = _fake_app_with_capturing_group()
    result = _make_synthetic_result(n_motions=5)
    n = visualizer.draw_all_motions(app, result, threshold=0.0)
    assert n == 5
    # All entries should belong to the motions group.
    for d in drawn:
        assert "Motion" in d["id"] or "KstAnalysis" in d["id"]


def test_draw_all_motions_threshold_one_renders_only_weakest():
    app, drawn = _fake_app_with_capturing_group()
    result = _make_synthetic_result(n_motions=5)
    n = visualizer.draw_all_motions(app, result, threshold=1.0)
    # threshold=1 means only the strictly-weakest survives.
    assert n == 1


def test_draw_all_motions_accepts_lists():
    app, drawn = _fake_app_with_capturing_group()
    Ri_list = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    mot_list = [[0, 0, 0, 1, 0, 0, 0, 0, float(i), float("inf")] for i in range(3)]
    result = SimpleNamespace(Ri=Ri_list, mot_all=mot_list)
    n = visualizer.draw_all_motions(app, result, threshold=0.0)
    assert n == 3


def test_draw_all_motions_handles_empty():
    app, _ = _fake_app_with_capturing_group()
    result = SimpleNamespace(Ri=np.zeros((0, 3)), mot_all=np.zeros((0, 10)))
    assert visualizer.draw_all_motions(app, result, threshold=0.0) == 0


def test_draw_all_motions_skips_non_finite_rows():
    app, _ = _fake_app_with_capturing_group()
    Ri = np.array([[float("inf"), float("inf"), float("inf")],
                   [1.0, 2.0, 3.0]])
    mot = np.array([
        [0, 0, 0, 1, 0, 0, 0, 0, 0, float("inf")],
        [0, 0, 0, 1, 0, 0, 0, 0, 1, float("inf")],
    ])
    result = SimpleNamespace(Ri=Ri, mot_all=mot)
    n = visualizer.draw_all_motions(app, result, threshold=0.0)
    assert n == 1


def test_clear_kst_motion_arrows_does_not_throw():
    app, _ = _fake_app_with_capturing_group()
    visualizer.clear_kst_motion_arrows(app)  # smoke test only
