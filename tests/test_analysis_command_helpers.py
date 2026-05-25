from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest


def _install_fusion_stubs():
    adsk = sys.modules.get("adsk")
    if adsk is None:
        adsk = types.ModuleType("adsk")
        sys.modules["adsk"] = adsk

    core = sys.modules.get("adsk.core")
    if core is None:
        core = getattr(adsk, "core", None)
        if core is None:
            core = types.ModuleType("adsk.core")
        sys.modules["adsk.core"] = core

    fusion = sys.modules.get("adsk.fusion")
    if fusion is None:
        fusion = getattr(adsk, "fusion", None)
        if fusion is None:
            fusion = types.ModuleType("adsk.fusion")
        sys.modules["adsk.fusion"] = fusion

    adsk.core = core
    adsk.fusion = fusion

    if "Point3D" not in getattr(core, "__dict__", {}):
        class _Point3D:
            def __init__(self, x, y, z):
                self.x = float(x)
                self.y = float(y)
                self.z = float(z)

            @staticmethod
            def create(x, y, z):
                return _Point3D(x, y, z)

        core.Point3D = _Point3D

    if "Color" not in getattr(core, "__dict__", {}):
        class _Color:
            def __init__(self, r, g, b, a):
                self.r = r
                self.g = g
                self.b = b
                self.a = a

            @staticmethod
            def create(r, g, b, a):
                return _Color(r, g, b, a)

        core.Color = _Color

    if "ObjectCollection" not in getattr(core, "__dict__", {}):
        class _ObjectCollection:
            def __init__(self):
                self._items = []

            @property
            def count(self):
                return len(self._items)

            def add(self, item):
                self._items.append(item)

            def item(self, index):
                return self._items[index]

            def __iter__(self):
                return iter(self._items)

            @staticmethod
            def create():
                return _ObjectCollection()

        core.ObjectCollection = _ObjectCollection


def _add_addin_path():
    addin = Path(__file__).resolve().parents[1] / "fusion360_addin" / "KstAnalysis"
    addin_str = str(addin)
    if addin_str not in sys.path:
        sys.path.insert(0, addin_str)


_install_fusion_stubs()
_add_addin_path()

from commands import analysis_command as ac  # noqa: E402


class Pt:
    def __init__(self, x, y, z):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class Line3D:
    def __init__(self, start, end):
        self.startPoint = start
        self.endPoint = end


class PlaneSurface3D:
    def __init__(self, normal):
        self.normal = normal


class Edge:
    def __init__(self, geometry, faces=None):
        self.geometry = geometry
        self.faces = faces or []


class Face:
    def __init__(self, geometry, point_on_face):
        self.geometry = geometry
        self.pointOnFace = point_on_face


class CopyPt(Pt):
    def copy(self):
        return CopyPt(self.x, self.y, self.z)

    def transformBy(self, transform):
        transform.apply_to(self)


class TranslationTransform:
    def __init__(self, dx, dy, dz):
        self.dx = float(dx)
        self.dy = float(dy)
        self.dz = float(dz)

    def apply_to(self, point):
        point.x += self.dx
        point.y += self.dy
        point.z += self.dz


class Sketch:
    def __init__(self, transform):
        self.transform = transform


class SketchPoint:
    def __init__(self, point, sketch):
        self.geometry = point
        self.parentSketch = sketch


class SketchLine:
    def __init__(self, start, end, sketch):
        self.geometry = Line3D(start, end)
        self.parentSketch = sketch


class PlaneGeometry:
    def __init__(self, origin, normal):
        self.origin = origin
        self.normal = normal


class ConstructionPlane:
    def __init__(self, origin, normal):
        self.geometry = PlaneGeometry(origin, normal)


def test_edge_point_selection_uses_edge_midpoint_not_click_point():
    edge = Edge(Line3D(Pt(1.0, 0.0, 2.0), Pt(3.0, 0.0, 6.0)))

    assert ac._get_point_from_entity(edge) == pytest.approx((20.0, 0.0, 40.0))


def test_sketch_point_selection_transforms_to_model_space(monkeypatch):
    monkeypatch.setattr(ac.adsk.fusion, "SketchPoint", SketchPoint, raising=False)
    entity = SketchPoint(CopyPt(1.0, 2.0, 3.0), Sketch(TranslationTransform(10.0, 0.0, -1.0)))

    assert ac._get_point_from_entity(entity) == pytest.approx((110.0, 20.0, 20.0))


def test_sketch_line_selection_transforms_midpoint_direction_and_length(monkeypatch):
    monkeypatch.setattr(ac.adsk.fusion, "SketchLine", SketchLine, raising=False)
    entity = SketchLine(
        CopyPt(0.0, 0.0, 0.0),
        CopyPt(0.0, 2.0, 0.0),
        Sketch(TranslationTransform(1.0, 0.0, 0.0)),
    )

    assert ac._get_point_from_entity(entity) == pytest.approx((10.0, 10.0, 0.0))
    assert ac._get_normal_or_axis_from_entity(entity) == pytest.approx((0.0, 1.0, 0.0))

    values, err = ac._line_constraint_from_edge(entity)

    assert err is None
    assert values["midpoint"] == pytest.approx((10.0, 10.0, 0.0))
    assert values["line_dir"] == pytest.approx((0.0, 1.0, 0.0))
    assert values["length"] == pytest.approx(20.0)


def test_construction_plane_selection_uses_origin_and_normal(monkeypatch):
    monkeypatch.setattr(ac.adsk.fusion, "ConstructionPlane", ConstructionPlane, raising=False)
    entity = ConstructionPlane(CopyPt(1.0, 2.0, 3.0), Pt(0.0, 0.0, 2.0))

    assert ac._get_point_from_entity(entity) == pytest.approx((10.0, 20.0, 30.0))
    assert ac._get_normal_or_axis_from_entity(entity) == pytest.approx((0.0, 0.0, 1.0))

    plane_type, props = ac._get_plane_properties_from_face(entity)

    assert plane_type == 1
    assert "100.0" in props


def test_line_from_edge_uses_full_edge_and_projected_normal_reference():
    edge = Edge(Line3D(Pt(1.0, 0.0, 0.0), Pt(0.0, 0.0, 1.0)))
    normal_ref = Face(PlaneSurface3D(Pt(0.0, 0.0, 1.0)), Pt(0.0, 0.0, 0.0))

    values, err = ac._line_constraint_from_edge(edge, normal_ref)

    assert err is None
    assert values["midpoint"] == pytest.approx((5.0, 0.0, 5.0))
    assert values["length"] == pytest.approx(math.sqrt(200.0))
    assert values["line_dir"] == pytest.approx((-math.sqrt(0.5), 0.0, math.sqrt(0.5)))
    assert values["constraint_dir"] == pytest.approx((math.sqrt(0.5), 0.0, math.sqrt(0.5)))


def test_line_two_points_xz_fallback_matches_case5_normal_convention():
    mid = (7.125, 18.0, 3.2)
    line_dir = (-0.6684988997099253, 0.0, 0.7437131309091021)
    length = 8.941
    half = length / 2.0
    p1 = tuple(mid[i] - half * line_dir[i] for i in range(3))
    p2 = tuple(mid[i] + half * line_dir[i] for i in range(3))

    values = ac._line_constraint_from_two_points(p1, p2)

    assert values is not None
    assert values["midpoint"] == pytest.approx(mid)
    assert values["line_dir"] == pytest.approx(line_dir)
    assert values["constraint_dir"] == pytest.approx((0.7437131309091021, 0.0, 0.6684988997099253))


def test_manual_line_values_normalize_valid_input():
    values, err = ac._manual_line_constraint_from_values(
        "180.975, 457.2, 81.28",
        "-3.093, 0, 3.441",
        "0.7437, 0, 0.6685",
        "227.105",
    )

    assert err is None
    assert values["midpoint"] == pytest.approx((180.975, 457.2, 81.28))
    assert values["line_dir"] == pytest.approx((-0.6684988997099253, 0.0, 0.7437131309091021))
    assert values["constraint_dir"] == pytest.approx((0.7437067157019643, 0.0, 0.6685060366367663))
    assert values["length"] == pytest.approx(227.105)


def test_manual_line_values_reject_nonperpendicular_normal():
    values, err = ac._manual_line_constraint_from_values(
        "0, 0, 0",
        "1, 0, 0",
        "1, 0, 0",
        "10",
    )

    assert values is None
    assert "perpendicular" in err
