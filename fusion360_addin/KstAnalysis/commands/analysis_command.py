"""
Fusion 360 command: KST Analysis Wizard.
Native (Fusion) command palette UI to:
- interactively pick (location, orientation) pairs from the model
- build a constraint list (CP table) inside the command
- write wizard_input.json
- run analysis via external Python (since Fusion's Python lacks numpy)
"""

import adsk.core
import adsk.fusion
import os
import json
import subprocess
import sys
import logging
import uuid
import threading

# Ensure add-in and (if not bundled) repo src are on path
_ADDIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ADDIN_DIR not in sys.path:
    sys.path.insert(0, _ADDIN_DIR)
if not os.path.exists(os.path.join(_ADDIN_DIR, "kst_rating_tool")):
    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_ADDIN_DIR)))
    _src = os.path.join(_REPO_ROOT, "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)


def _is_fusion_entity(entity, class_name):
    cls = getattr(adsk.fusion, class_name, None)
    if cls is None:
        return False
    try:
        return isinstance(entity, cls)
    except TypeError:
        return False


def _get_point_from_entity(entity):
    """Return (x,y,z) from a face, edge, or vertex.

    Fusion internal length units are centimeters; we convert them to millimeters
    so the JSON + external analysis use a consistent mm coordinate system.
    """
    CM_TO_MM = 10.0
    def _cm_to_mm(v):
        return float(v) * CM_TO_MM
    if hasattr(entity, "pointOnFace"):
        p = entity.pointOnFace
        return (_cm_to_mm(p.x), _cm_to_mm(p.y), _cm_to_mm(p.z))

    # Sketch entities store geometry in sketch space; transform before generic geometry handling.
    if _is_fusion_entity(entity, "SketchPoint"):
        try:
            sketch = entity.parentSketch
            pt = entity.geometry.copy()
            pt.transformBy(sketch.transform)
            return (_cm_to_mm(pt.x), _cm_to_mm(pt.y), _cm_to_mm(pt.z))
        except Exception:
            pass

    if _is_fusion_entity(entity, "SketchLine"):
        try:
            sketch = entity.parentSketch
            line_geom = entity.geometry
            start_pt = line_geom.startPoint
            end_pt = line_geom.endPoint
            transform = sketch.transform
            start_model = start_pt.copy()
            start_model.transformBy(transform)
            end_model = end_pt.copy()
            end_model.transformBy(transform)
            return (
                _cm_to_mm((start_model.x + end_model.x) / 2),
                _cm_to_mm((start_model.y + end_model.y) / 2),
                _cm_to_mm((start_model.z + end_model.z) / 2),
            )
        except Exception:
            pass

    if _is_fusion_entity(entity, "ConstructionPlane"):
        try:
            origin = entity.geometry.origin
            return (_cm_to_mm(origin.x), _cm_to_mm(origin.y), _cm_to_mm(origin.z))
        except Exception:
            pass

    if hasattr(entity, "geometry"):
        geom = entity.geometry
        # BRepVertex.geometry → Point3D (has x/y/z but no origin or startPoint)
        if hasattr(geom, "x") and hasattr(geom, "y") and hasattr(geom, "z") and not hasattr(geom, "origin"):
            return (_cm_to_mm(geom.x), _cm_to_mm(geom.y), _cm_to_mm(geom.z))
        if hasattr(geom, "origin"):
            o = geom.origin
            return (_cm_to_mm(o.x), _cm_to_mm(o.y), _cm_to_mm(o.z))
        if hasattr(geom, "startPoint"):
            s, e = geom.startPoint, geom.endPoint
            return (
                _cm_to_mm((s.x + e.x) / 2),
                _cm_to_mm((s.y + e.y) / 2),
                _cm_to_mm((s.z + e.z) / 2),
            )
    if hasattr(entity, "boundingBox"):
        box = entity.boundingBox
        p = box.minPoint
        return (
            _cm_to_mm((p.x + box.maxPoint.x) / 2),
            _cm_to_mm((p.y + box.maxPoint.y) / 2),
            _cm_to_mm((p.z + box.maxPoint.z) / 2),
        )

    return None


def _normalize_vec3(vx, vy, vz):
    """Return a unit vector or None if too small."""
    L = (vx * vx + vy * vy + vz * vz) ** 0.5
    if L > 1e-10:
        return (vx / L, vy / L, vz / L)
    return None


def _parse_numeric_values(text):
    try:
        return [float(x.strip()) for x in str(text).replace(",", " ").split() if str(x).strip()]
    except Exception:
        return []


def _parse_vec3_values(text):
    vals = _parse_numeric_values(text)
    if len(vals) != 3:
        return None
    return vals


def _vec3_to_storage_str(vec):
    return "{}, {}, {}".format(float(vec[0]), float(vec[1]), float(vec[2]))


def _iter_collection_items(collection):
    if collection is None:
        return
    try:
        for item in collection:
            yield item
        return
    except TypeError:
        pass
    try:
        count = int(collection.count)
    except Exception:
        count = 0
    for i in range(count):
        try:
            yield collection.item(i)
        except Exception:
            continue


def _try_get_axis_dir_from_entity(entity):
    """
    Return a unit vector along the geometric axis for:
    - straight line edges
    - circular edges (hole circumference) via their circle axis
    - cylindrical/conical faces via their cylinder/cone axis
    Returns None if it cannot infer an axis direction.
    """
    geom = getattr(entity, "geometry", None)
    if geom is None:
        return None

    # Many Fusion curve/surface geometry types expose an `axis`.
    if hasattr(geom, "axis"):
        a = geom.axis
        # axis may be a Line3D (direction property)...
        if hasattr(a, "direction"):
            d = a.direction
            v = _normalize_vec3(d.x, d.y, d.z)
            if v is not None:
                return v
        # ...or a Vector3D with x/y/z.
        if hasattr(a, "x") and hasattr(a, "y") and hasattr(a, "z"):
            v = _normalize_vec3(a.x, a.y, a.z)
            if v is not None:
                return v
        # ...or a line-like object with start/end points.
        if hasattr(a, "startPoint") and hasattr(a, "endPoint"):
            s, e = a.startPoint, a.endPoint
            v = _normalize_vec3(e.x - s.x, e.y - s.y, e.z - s.z)
            if v is not None:
                return v

    # Straight edge direction from start/end points.
    if hasattr(geom, "startPoint") and hasattr(geom, "endPoint"):
        s, e = geom.startPoint, geom.endPoint
        v = _normalize_vec3(e.x - s.x, e.y - s.y, e.z - s.z)
        if v is not None:
            return v

    if hasattr(geom, "direction"):
        d = geom.direction
        v = _normalize_vec3(d.x, d.y, d.z)
        if v is not None:
            return v

    # BRepFace with NURBS geometry — derive axis from circular boundary edges
    # (handles stitched IGES surfaces whose surface type degrades to NurbsSurface3D).
    if hasattr(entity, "loops"):
        try:
            for loop in entity.loops:
                for edge in loop.edges:
                    eg = getattr(edge, "geometry", None)
                    if eg is None:
                        continue
                    if hasattr(eg, "normal"):
                        n = eg.normal
                        v = _normalize_vec3(n.x, n.y, n.z)
                        if v is not None:
                            return v
                    if hasattr(eg, "axis"):
                        a = eg.axis
                        if hasattr(a, "direction"):
                            d = a.direction
                            v = _normalize_vec3(d.x, d.y, d.z)
                            if v is not None:
                                return v
                        if hasattr(a, "x") and hasattr(a, "y") and hasattr(a, "z"):
                            v = _normalize_vec3(a.x, a.y, a.z)
                            if v is not None:
                                return v
                        if hasattr(a, "startPoint") and hasattr(a, "endPoint"):
                            s, e = a.startPoint, a.endPoint
                            v = _normalize_vec3(e.x - s.x, e.y - s.y, e.z - s.z)
                            if v is not None:
                                return v
        except Exception:
            pass

    return None


def _get_normal_or_axis_from_entity(entity):
    """
    Return a unit vector for a picked entity:
    - cylindrical/circular geometry -> axis direction (pin axis / hole centerline)
    - planar faces -> face normal
    - straight line edges -> edge direction
    - sketch lines -> line direction
    - construction planes -> plane normal
    """
    # SketchLine: direction from transformed start/end points.
    if _is_fusion_entity(entity, "SketchLine"):
        try:
            sketch = entity.parentSketch
            line_geom = entity.geometry
            start_pt = line_geom.startPoint
            end_pt = line_geom.endPoint
            transform = sketch.transform
            start_model = start_pt.copy()
            start_model.transformBy(transform)
            end_model = end_pt.copy()
            end_model.transformBy(transform)
            v = _normalize_vec3(end_model.x - start_model.x, end_model.y - start_model.y, end_model.z - start_model.z)
            if v is not None:
                return v
        except Exception:
            pass

    # ConstructionPlane: normal from plane geometry.
    if _is_fusion_entity(entity, "ConstructionPlane"):
        try:
            normal = entity.geometry.normal
            v = _normalize_vec3(normal.x, normal.y, normal.z)
            if v is not None:
                return v
        except Exception:
            pass

    axis = _try_get_axis_dir_from_entity(entity)
    if axis is not None:
        return axis

    geom = getattr(entity, "geometry", None)
    if geom is not None and hasattr(geom, "normal"):
        n = geom.normal
        v = _normalize_vec3(n.x, n.y, n.z)
        if v is not None:
            return v

    if hasattr(entity, "pointOnFace") and hasattr(entity, "normal"):
        n = entity.normal
        if n:
            v = _normalize_vec3(n.x, n.y, n.z)
            if v is not None:
                return v

    # NURBS faces: evaluate normal at a point on the surface.
    if hasattr(entity, "evaluator") and hasattr(entity, "pointOnFace"):
        try:
            ev = entity.evaluator
            ok, normal = ev.getNormalAtPoint(entity.pointOnFace)
            if ok and normal:
                v = _normalize_vec3(normal.x, normal.y, normal.z)
                if v is not None:
                    return v
        except Exception:
            pass

    return (0.0, 0.0, 1.0)


def _compute_orthonormal_basis_from_normal(nx, ny, nz):
    """Return two unit vectors (ux, uy, uz), (vx, vy, vz) orthogonal to (nx, ny, nz)."""
    # Pick an arbitrary vector not parallel to the normal
    if abs(nx) < 0.9:
        ax, ay, az = 1.0, 0.0, 0.0
    else:
        ax, ay, az = 0.0, 1.0, 0.0
    # u = normal x a
    ux = ny * az - nz * ay
    uy = nz * ax - nx * az
    uz = nx * ay - ny * ax
    L = (ux * ux + uy * uy + uz * uz) ** 0.5
    if L < 1e-10:
        # Fallback to a fixed direction
        ux, uy, uz = 1.0, 0.0, 0.0
        L = 1.0
    ux /= L
    uy /= L
    uz /= L
    # v = normal x u
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    L2 = (vx * vx + vy * vy + vz * vz) ** 0.5
    if L2 < 1e-10:
        vx, vy, vz = 0.0, 1.0, 0.0
        L2 = 1.0
    vx /= L2
    vy /= L2
    vz /= L2
    return (ux, uy, uz), (vx, vy, vz)


def _get_plane_properties_from_face(face_ent, force_type=None):
    """Compute (plane_type, plane_prop_str) for a Fusion face.

    - Rectangular (type 1): plane_prop_str has 8 values
      ux, uy, uz, width, vx, vy, vz, height
    - Circular (type 2): plane_prop_str has 1 value: radius

    force_type:
        None  — auto-detect circular faces from Fusion geometry type name
        1     — always use rectangular in-plane bounds (even on cylindrical faces)
        2     — always use circular approximation from sampled points

    Falls back to a small default rectangle if geometry details are unavailable.
    """
    try:
        CM_TO_MM = 10.0

        # ConstructionPlane (origin plane): infinite plane with no bounds.
        if _is_fusion_entity(face_ent, "ConstructionPlane"):
            nx, ny, nz = _get_normal_or_axis_from_entity(face_ent)
            (ux, uy, uz), (vx, vy, vz) = _compute_orthonormal_basis_from_normal(nx, ny, nz)
            width = height = 10.0
            prop_str = f"{ux}, {uy}, {uz}, {width * CM_TO_MM}, {vx}, {vy}, {vz}, {height * CM_TO_MM}"
            return 1, prop_str

        geom = getattr(face_ent, "geometry", None)
        # Normal as unit vector
        nx, ny, nz = _get_normal_or_axis_from_entity(face_ent)

        # Detect circular faces (cylinders / cones, etc.) via geometry type name if available.
        # Also check boundary edges for circles/arcs (handles NURBS from IGES imports).
        geom_type = type(geom).__name__ if geom is not None else ""
        if force_type == 1:
            is_circular = False
        elif force_type == 2:
            is_circular = True
        else:
            is_circular = geom_type.lower().startswith(("cylinder", "cone", "sphere"))
            if not is_circular and hasattr(face_ent, "loops"):
                try:
                    for loop in face_ent.loops:
                        for edge in loop.edges:
                            eg = getattr(edge, "geometry", None)
                            if eg is None:
                                continue
                            eg_type = type(eg).__name__.lower()
                            is_arc_or_circle = ("circle" in eg_type or "arc" in eg_type
                                                or hasattr(eg, "radius"))
                            if is_arc_or_circle:
                                is_circular = True
                                break
                        if is_circular:
                            break
                except Exception:
                    pass

        # Gather sample points on the face from its vertices (or use bounding box as fallback)
        pts = []
        try:
            edges = list(getattr(face_ent, "edges", []))
            for e in edges:
                g = getattr(e, "geometry", None)
                # Prefer explicit vertices if available
                if hasattr(g, "startPoint") and hasattr(g, "endPoint"):
                    s, ed = g.startPoint, g.endPoint
                    pts.append((s.x, s.y, s.z))
                    pts.append((ed.x, ed.y, ed.z))
        except Exception:
            pts = []

        if not pts and hasattr(face_ent, "boundingBox"):
            box = face_ent.boundingBox
            pmin = box.minPoint
            pmax = box.maxPoint
            pts = [
                (pmin.x, pmin.y, pmin.z),
                (pmax.x, pmax.y, pmax.z),
            ]

        # Face center
        if hasattr(face_ent, "pointOnFace"):
            c = face_ent.pointOnFace
            cx, cy, cz = c.x, c.y, c.z
        else:
            if pts:
                sx = sum(p[0] for p in pts) / len(pts)
                sy = sum(p[1] for p in pts) / len(pts)
                sz = sum(p[2] for p in pts) / len(pts)
            else:
                sx = sy = sz = 0.0
            cx, cy, cz = sx, sy, sz

        if not pts:
            # No geometry detail; return small default rectangle
            (ux, uy, uz), (vx, vy, vz) = _compute_orthonormal_basis_from_normal(nx, ny, nz)
            width = height = 1.0
            prop_str = f"{ux}, {uy}, {uz}, {width * CM_TO_MM}, {vx}, {vy}, {vz}, {height * CM_TO_MM}"
            return 1, prop_str

        # Build in-plane basis: use uDirection/vDirection when available, else algebraic basis.
        # Fusion's uDirection/vDirection are NOT guaranteed unit; normalize them.
        if geom is not None and hasattr(geom, "uDirection") and hasattr(geom, "vDirection"):
            udir = geom.uDirection
            vdir = geom.vDirection
            uL = (udir.x**2 + udir.y**2 + udir.z**2) ** 0.5
            vL = (vdir.x**2 + vdir.y**2 + vdir.z**2) ** 0.5
            if uL > 1e-10 and vL > 1e-10:
                (ux, uy, uz) = (udir.x / uL, udir.y / uL, udir.z / uL)
                (vx, vy, vz) = (vdir.x / vL, vdir.y / vL, vdir.z / vL)
            else:
                (ux, uy, uz), (vx, vy, vz) = _compute_orthonormal_basis_from_normal(nx, ny, nz)
        else:
            (ux, uy, uz), (vx, vy, vz) = _compute_orthonormal_basis_from_normal(nx, ny, nz)

        # Project points into the in-plane basis
        def _dot(ax, ay, az, bx, by, bz):
            return ax * bx + ay * by + az * bz

        u_vals = []
        v_vals = []
        for (px, py, pz) in pts:
            rx, ry, rz = px - cx, py - cy, pz - cz
            u_vals.append(_dot(rx, ry, rz, ux, uy, uz))
            v_vals.append(_dot(rx, ry, rz, vx, vy, vz))

        if not u_vals or not v_vals:
            width = height = 1.0
        else:
            width = max(u_vals) - min(u_vals)
            height = max(v_vals) - min(v_vals)
            # Guard against degenerate ranges
            if abs(width) < 1e-6:
                width = 1.0
            if abs(height) < 1e-6:
                height = 1.0

        if is_circular:
            # Approximate radius from average distance to center projected in plane
            radii = []
            for (px, py, pz) in pts:
                rx, ry, rz = px - cx, py - cy, pz - cz
                # remove normal component
                n_dot = _dot(rx, ry, rz, nx, ny, nz)
                tx, ty, tz = rx - n_dot * nx, ry - n_dot * ny, rz - n_dot * nz
                r = (tx * tx + ty * ty + tz * tz) ** 0.5
                radii.append(r)
            radius = sum(radii) / len(radii) if radii else min(width, height) / 2.0
            if radius <= 0:
                radius = 1.0
            return 2, f"{radius * CM_TO_MM}"

        # Rectangular plane
        prop_str = f"{ux}, {uy}, {uz}, {width * CM_TO_MM}, {vx}, {vy}, {vz}, {height * CM_TO_MM}"
        return 1, prop_str
    except Exception:
        # Fallback: small default rectangle aligned with computed normal
        nx, ny, nz = _get_normal_or_axis_from_entity(face_ent)
        (ux, uy, uz), (vx, vy, vz) = _compute_orthonormal_basis_from_normal(nx, ny, nz)
        width = height = 1.0
        prop_str = f"{ux}, {uy}, {uz}, {width * CM_TO_MM}, {vx}, {vy}, {vz}, {height * CM_TO_MM}"
        return 1, prop_str


def _get_constraint_normal_for_edge(edge_ent, line_dir):
    return _get_line_constraint_normal(edge_ent, None, line_dir)


def _project_perpendicular_to_line(vec, line_dir):
    """Project vec perpendicular to line_dir and normalize."""
    if vec is None or line_dir is None:
        return None
    ldir = _normalize_vec3(float(line_dir[0]), float(line_dir[1]), float(line_dir[2]))
    if ldir is None:
        return None
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    dot = vx * ldir[0] + vy * ldir[1] + vz * ldir[2]
    return _normalize_vec3(vx - dot * ldir[0], vy - dot * ldir[1], vz - dot * ldir[2])


def _fallback_line_constraint_normal(line_dir):
    """Return a stable unit vector perpendicular to line_dir."""
    ldir = _normalize_vec3(float(line_dir[0]), float(line_dir[1]), float(line_dir[2]))
    if ldir is None:
        return (0.0, 0.0, 1.0)

    # Case 5 diagonal ribs lie in XZ. This convention reproduces the dissertation
    # normal when no face reference is available.
    if abs(ldir[1]) < 1e-8:
        candidate = _normalize_vec3(ldir[2], 0.0, -ldir[0])
        if candidate is not None:
            return candidate

    (u, _v) = _compute_orthonormal_basis_from_normal(*ldir)
    return u


def _get_adjacent_face_constraint_normal(edge_ent, line_dir):
    try:
        for face in _iter_collection_items(getattr(edge_ent, "faces", None)):
            projected = _project_perpendicular_to_line(_get_normal_or_axis_from_entity(face), line_dir)
            if projected is not None:
                return projected
    except Exception:
        pass
    return None


def _get_line_constraint_normal(edge_ent, normal_ref_ent, line_dir):
    """Return a unit vector perpendicular to line_dir for a Line constraint.

    Normal reference is preferred when the user supplies one. Otherwise adjacent
    face normals are tried, then a stable algebraic fallback is used.
    """
    if normal_ref_ent is not None:
        projected = _project_perpendicular_to_line(_get_normal_or_axis_from_entity(normal_ref_ent), line_dir)
        if projected is not None:
            return projected

    adjacent = _get_adjacent_face_constraint_normal(edge_ent, line_dir)
    if adjacent is not None:
        return adjacent

    return _fallback_line_constraint_normal(line_dir)


def _line_constraint_from_two_points(p1, p2, ent1=None, ent2=None, normal_ref_ent=None):
    """Build midpoint, line direction, constraint normal, and length from two mm points."""
    if p1 is None or p2 is None:
        return None
    mx = (p1[0] + p2[0]) / 2.0
    my = (p1[1] + p2[1]) / 2.0
    mz = (p1[2] + p2[2]) / 2.0
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    length = (dx * dx + dy * dy + dz * dz) ** 0.5
    if length < 1e-10:
        return None
    line_dir = (dx / length, dy / length, dz / length)

    normal = None
    if normal_ref_ent is not None:
        normal = _project_perpendicular_to_line(_get_normal_or_axis_from_entity(normal_ref_ent), line_dir)
    if normal is None:
        for ent in (ent1, ent2):
            normal = _get_adjacent_face_constraint_normal(ent, line_dir)
            if normal is not None:
                break
    if normal is None:
        normal = _fallback_line_constraint_normal(line_dir)

    return {
        "midpoint": (mx, my, mz),
        "line_dir": line_dir,
        "constraint_dir": normal,
        "length": length,
    }


def _line_constraint_from_edge(edge_ent, normal_ref_ent=None):
    # SketchLine: transform to model space.
    if _is_fusion_entity(edge_ent, "SketchLine"):
        try:
            sketch = edge_ent.parentSketch
            line_geom = edge_ent.geometry
            start_pt = line_geom.startPoint
            end_pt = line_geom.endPoint
            transform = sketch.transform
            start_model = start_pt.copy()
            start_model.transformBy(transform)
            end_model = end_pt.copy()
            end_model.transformBy(transform)
            p1 = (start_model.x * 10.0, start_model.y * 10.0, start_model.z * 10.0)
            p2 = (end_model.x * 10.0, end_model.y * 10.0, end_model.z * 10.0)
            values = _line_constraint_from_two_points(p1, p2, edge_ent, None, normal_ref_ent)
            if values is None:
                return None, "Selected sketch line is too short for Line constraint."
            return values, None
        except Exception as e:
            return None, f"Failed to process sketch line: {e}"

    geom = getattr(edge_ent, "geometry", None)
    if not geom or not hasattr(geom, "startPoint") or not hasattr(geom, "endPoint"):
        return None, "Selected entity is not a valid edge for Line constraint."
    if "line" not in type(geom).__name__.lower():
        return None, "Selected edge is not a straight line for Line constraint."
    s, e = geom.startPoint, geom.endPoint
    p1 = (s.x * 10.0, s.y * 10.0, s.z * 10.0)
    p2 = (e.x * 10.0, e.y * 10.0, e.z * 10.0)
    values = _line_constraint_from_two_points(p1, p2, edge_ent, None, normal_ref_ent)
    if values is None:
        return None, "Selected edge is too short for Line constraint."
    return values, None


def _manual_line_constraint_from_values(midpoint_text, line_dir_text, constraint_dir_text, length_text):
    midpoint = _parse_vec3_values(midpoint_text)
    if midpoint is None:
        return None, "Line midpoint must contain exactly three numbers."

    line_dir_raw = _parse_vec3_values(line_dir_text)
    if line_dir_raw is None:
        return None, "Line direction must contain exactly three numbers."
    line_dir = _normalize_vec3(float(line_dir_raw[0]), float(line_dir_raw[1]), float(line_dir_raw[2]))
    if line_dir is None:
        return None, "Line direction must be nonzero."

    cdir_raw = _parse_vec3_values(constraint_dir_text)
    if cdir_raw is None:
        return None, "Constraint normal must contain exactly three numbers."
    cdir = _normalize_vec3(float(cdir_raw[0]), float(cdir_raw[1]), float(cdir_raw[2]))
    if cdir is None:
        return None, "Constraint normal must be nonzero."

    dot = line_dir[0] * cdir[0] + line_dir[1] * cdir[1] + line_dir[2] * cdir[2]
    if abs(dot) > 1e-3:
        return None, "Line direction and constraint normal must be perpendicular."

    try:
        length = float(str(length_text).strip())
    except Exception:
        return None, "Line length must be a number."
    if length <= 1e-10:
        return None, "Line length must be positive."

    return {
        "midpoint": tuple(float(v) for v in midpoint),
        "line_dir": line_dir,
        "constraint_dir": cdir,
        "length": length,
    }, None


def _line_constraint_row_from_values(cp_name, values):
    return {
        "cp_name": cp_name,
        "type": "Line",
        "location": _vec3_to_storage_str(values["midpoint"]),
        "orientation": _vec3_to_storage_str(values["line_dir"]),
        "line_length": float(values["length"]),
        "constraint_dir": _vec3_to_storage_str(values["constraint_dir"]),
    }


def _pick_two_vertices_for_line(app):
    """Prompt user to select two vertices in Fusion; return (origin_str, direction_str) or (None, None)."""
    ui = app.userInterface
    try:
        sel1 = ui.selectEntity("Select first vertex (line start)", "Vertices")
        if not sel1:
            return (None, None)
        sel2 = ui.selectEntity("Select second vertex (line end)", "Vertices")
        if not sel2:
            return (None, None)
        p1 = _get_point_from_entity(sel1.entity)
        p2 = _get_point_from_entity(sel2.entity)
        if p1 is None or p2 is None:
            return (None, None)
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dz = p2[2] - p1[2]
        L = (dx*dx + dy*dy + dz*dz) ** 0.5
        if L < 1e-10:
            return (None, None)
        nx, ny, nz = dx / L, dy / L, dz / L
        origin_str = "{}, {}, {}".format(p1[0], p1[1], p1[2])
        direction_str = "{}, {}, {}".format(nx, ny, nz)
        return (origin_str, direction_str)
    except Exception:
        return (None, None)


class AnalysisCommand:
    _handlers = []

    @classmethod
    def register(cls, cmd_id, panel):
        app = adsk.core.Application.get()
        ui = app.userInterface
        cmd_defs = ui.commandDefinitions
        cmd_def = cmd_defs.addButtonDefinition(
            cmd_id,
            "KST Analysis Wizard",
            "Open KST Constraint Analysis Wizard",
            ""
        )

        # Fusion API (recent versions) requires an EventHandler object, not a bare function.
        class _CommandCreatedHandler(adsk.core.CommandCreatedEventHandler):
            def __init__(self):
                super().__init__()

            def notify(self, args):
                cls._on_command_created(args)

        created_handler = _CommandCreatedHandler()
        cmd_def.commandCreated.add(created_handler)
        cls._handlers.append(created_handler)

        if panel:
            panel.controls.addCommand(cmd_def)

    @classmethod
    def _on_command_created(cls, args):
        app = adsk.core.Application.get()
        ui = app.userInterface
        cmd = args.command
        cmd_inputs = cmd.commandInputs

        # ---- Output dir (Documents/KstAnalysis) ----
        if sys.platform == "win32":
            docs = os.path.join(os.environ.get("USERPROFILE", ""), "Documents")
        else:
            docs = os.path.expanduser("~/Documents")
        output_dir = os.path.join(docs, "KstAnalysis")

        # Best-effort script resolution for external analysis execution.
        # Check bundle-local scripts first (standalone install), then repo-relative.
        repo_root_guess = os.path.abspath(os.path.join(_ADDIN_DIR, os.pardir, os.pardir))
        wizard_script_candidates = [
            os.path.join(_ADDIN_DIR, "scripts", "run_wizard_analysis.py"),
            os.path.join(repo_root_guess, "scripts", "run_wizard_analysis.py"),
            os.path.join(os.path.abspath(os.path.join(_ADDIN_DIR, os.pardir)), "scripts", "run_wizard_analysis.py"),
            os.path.join(
                os.path.abspath(os.path.join(_ADDIN_DIR, os.pardir, os.pardir, os.pardir)),
                "scripts",
                "run_wizard_analysis.py",
            ),
        ]
        wizard_script = next(
            (p for p in wizard_script_candidates if os.path.isfile(p)),
            wizard_script_candidates[0],
        )

        # ---- Detect document display units ----
        _doc_unit_label = "Millimeters (mm)"
        try:
            _design = adsk.fusion.Design.cast(app.activeProduct)
            if _design and hasattr(_design, "unitsManager"):
                _du = _design.unitsManager.defaultLengthUnits
                if _du == "in":
                    _doc_unit_label = "Inches (in)"
                elif _du == "cm":
                    _doc_unit_label = "Centimeters (cm)"
        except Exception:
            pass

        # ---- In-command state ----
        state = {
            "constraints": [],  # list[dict]: {cp_name,type,location,orientation}
            "output_dir": output_dir,
            "wizard_script": wizard_script,
            "wizard_script_candidates": wizard_script_candidates,
            "display_unit": _doc_unit_label,
        }

        # ---- Logging ----
        log_path = os.path.join(output_dir, "fusion_wizard.log")
        logger = logging.getLogger("kst_fusion_wizard")
        run_id = uuid.uuid4().hex
        state["run_id"] = run_id
        completion_event_id = f"KstAnalysisCompletion_{run_id}"
        state["completion_event_id"] = completion_event_id
        if not logger.handlers:
            logger.setLevel(logging.DEBUG)
            try:
                fh = logging.FileHandler(log_path, encoding="utf-8")
                fmt = logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
                )
                fh.setFormatter(fmt)
                logger.addHandler(fh)
            except Exception:
                # If logging setup fails, continue silently; Fusion UI is primary feedback channel.
                pass

        def _step(step_name, event, **fields):
            """Write a single trace line for a step in this run."""
            try:
                # Avoid huge blobs; callers may still pass full_values on purpose.
                field_parts = []
                for k, v in fields.items():
                    if v is None:
                        continue
                    field_parts.append(f"{k}={v}")
                extra = " ".join(field_parts)
                if extra:
                    logger.debug("run=%s step=%s event=%s %s", run_id, step_name, event, extra)
                else:
                    logger.debug("run=%s step=%s event=%s", run_id, step_name, event)
            except Exception:
                pass

        # ---- UI: Pickers ----
        help_box = cmd_inputs.addTextBoxCommandInput(
            "kst_help",
            "How to use",
            "Pick a <b>Location</b> (vertex, edge midpoint, or face point) and an <b>Orientation</b> (face normal), then click <b>Add Constraint</b>.",
            3,
            True,
        )

        name_in = cmd_inputs.addStringValueInput("kst_cp_name", "CP Name", "C_point1")

        type_in = cmd_inputs.addDropDownCommandInput("kst_cp_type", "Type", adsk.core.DropDownStyles.TextListDropDownStyle)
        for t in ("Point", "Pin", "Line", "Plane"):
            type_in.listItems.add(t, t == "Point")

        orient_method_point = cmd_inputs.addDropDownCommandInput(
            "kst_orient_method_point",
            "Orientation method",
            adsk.core.DropDownStyles.TextListDropDownStyle,
        )
        for name in ("Normal to Plane", "Two Points", "Along Line/Axis"):
            orient_method_point.listItems.add(name, name == "Normal to Plane")

        orient_method_line = cmd_inputs.addDropDownCommandInput(
            "kst_orient_method_line",
            "Line method",
            adsk.core.DropDownStyles.TextListDropDownStyle,
        )
        for name in ("Select Edge", "Two Points", "Manual Values"):
            orient_method_line.listItems.add(name, name == "Select Edge")
        orient_method_line.isVisible = False

        # -- Selection inputs: one pair per distinct picking mode --
        # Point / Pin: location + orientation
        loc_sel = cmd_inputs.addSelectionInput(
            "kst_loc",
            "Location",
            "Pick a vertex (including sketch vertex), edge (uses midpoint), face (uses surface point), sketch line (uses midpoint), or origin plane (uses plane origin)."
        )
        loc_sel.addSelectionFilter("Vertices")
        loc_sel.addSelectionFilter("SketchPoints")
        loc_sel.addSelectionFilter("Edges")
        loc_sel.addSelectionFilter("Faces")
        loc_sel.addSelectionFilter("SketchLines")
        loc_sel.addSelectionFilter("ConstructionPlanes")
        loc_sel.setSelectionLimits(0, 1)

        orient_sel = cmd_inputs.addSelectionInput(
            "kst_orient",
            "Orientation",
            "Pick a face (normal direction), edge (axis direction), sketch line (axis direction), or origin plane (normal direction)."
        )
        orient_sel.addSelectionFilter("Faces")
        orient_sel.addSelectionFilter("Edges")
        orient_sel.addSelectionFilter("SketchLines")
        orient_sel.addSelectionFilter("ConstructionPlanes")
        orient_sel.setSelectionLimits(0, 1)

        # Line / Select Edge
        edge_sel = cmd_inputs.addSelectionInput(
            "kst_edge",
            "Contact edge",
            "Pick a straight edge or sketch line that defines the line contact."
        )
        edge_sel.addSelectionFilter("Edges")
        edge_sel.addSelectionFilter("SketchLines")
        edge_sel.setSelectionLimits(0, 1)
        edge_sel.isVisible = False

        # Line / Two Points
        pt1_sel = cmd_inputs.addSelectionInput(
            "kst_pt1",
            "Point 1",
            "Pick a vertex (including sketch vertex), edge midpoint, sketch line midpoint, or origin plane origin for the first line endpoint."
        )
        pt1_sel.addSelectionFilter("Vertices")
        pt1_sel.addSelectionFilter("SketchPoints")
        pt1_sel.addSelectionFilter("Edges")
        pt1_sel.addSelectionFilter("SketchLines")
        pt1_sel.addSelectionFilter("ConstructionPlanes")
        pt1_sel.setSelectionLimits(0, 1)
        pt1_sel.isVisible = False

        pt2_sel = cmd_inputs.addSelectionInput(
            "kst_pt2",
            "Point 2",
            "Pick a vertex (including sketch vertex), edge midpoint, sketch line midpoint, or origin plane origin for the second line endpoint."
        )
        pt2_sel.addSelectionFilter("Vertices")
        pt2_sel.addSelectionFilter("SketchPoints")
        pt2_sel.addSelectionFilter("Edges")
        pt2_sel.addSelectionFilter("SketchLines")
        pt2_sel.addSelectionFilter("ConstructionPlanes")
        pt2_sel.setSelectionLimits(0, 1)
        pt2_sel.isVisible = False

        line_normal_ref_sel = cmd_inputs.addSelectionInput(
            "kst_line_normal_ref",
            "Normal reference",
            "Optional: pick a face, edge, sketch line, or origin plane that defines the Line constraint normal."
        )
        line_normal_ref_sel.addSelectionFilter("Faces")
        line_normal_ref_sel.addSelectionFilter("Edges")
        line_normal_ref_sel.addSelectionFilter("SketchLines")
        line_normal_ref_sel.addSelectionFilter("ConstructionPlanes")
        line_normal_ref_sel.setSelectionLimits(0, 1)
        line_normal_ref_sel.isVisible = False

        # Plane
        face_sel = cmd_inputs.addSelectionInput(
            "kst_face",
            "Contact face",
            "Pick a face or origin plane for the plane contact."
        )
        face_sel.addSelectionFilter("Faces")
        face_sel.addSelectionFilter("ConstructionPlanes")
        face_sel.setSelectionLimits(0, 1)
        face_sel.isVisible = False

        # Use BoolValue inputs as "action buttons" (Fusion renders them reliably without icon resources).
        add_action = cmd_inputs.addBoolValueInput("kst_add", "Add Constraint", False, "", False)
        update_action = cmd_inputs.addBoolValueInput("kst_update", "Update Selected", False, "", False)
        remove_last_action = cmd_inputs.addBoolValueInput("kst_remove_last", "Remove Last", False, "", False)
        clear_all_action = cmd_inputs.addBoolValueInput("kst_clear_all", "Clear All", False, "", False)
        save_cfg_action = cmd_inputs.addBoolValueInput("kst_save_cfg", "Save Config", False, "", False)
        load_cfg_action = cmd_inputs.addBoolValueInput("kst_load_cfg", "Load Config", False, "", False)
        invert_dir = cmd_inputs.addBoolValueInput("kst_invert_dir", "Invert Direction", True, "", False)
        edit_index_in = cmd_inputs.addStringValueInput("kst_edit_index", "Edit Index", "1")

        plane_shape_in = cmd_inputs.addDropDownCommandInput(
            "kst_plane_shape",
            "Plane size mode",
            adsk.core.DropDownStyles.TextListDropDownStyle,
        )
        for name in ("Auto (from face)", "Rectangular", "Circular"):
            plane_shape_in.listItems.add(name, name == "Auto (from face)")
        plane_shape_in.isVisible = False

        plane_prop_manual = cmd_inputs.addStringValueInput(
            "kst_plane_prop_manual",
            "Plane prop override (optional, mm)",
            "Leave empty to use face + mode above. Rectangular: 8 numbers "
            "(ux,uy,uz, xlen, vx,vy,vz, ylen). Circular: 1 number (radius).",
        )
        plane_prop_manual.isVisible = False

        line_manual_midpoint = cmd_inputs.addStringValueInput(
            "kst_line_manual_midpoint",
            "Line midpoint (mm)",
            "",
        )
        line_manual_midpoint.isVisible = False
        line_manual_dir = cmd_inputs.addStringValueInput(
            "kst_line_manual_dir",
            "Line direction Wxyz",
            "",
        )
        line_manual_dir.isVisible = False
        line_manual_normal = cmd_inputs.addStringValueInput(
            "kst_line_manual_normal",
            "Constraint normal Nxyz",
            "",
        )
        line_manual_normal.isVisible = False
        line_manual_length = cmd_inputs.addStringValueInput(
            "kst_line_manual_length",
            "Line length (mm)",
            "",
        )
        line_manual_length.isVisible = False

        display_unit_in = cmd_inputs.addDropDownCommandInput(
            "kst_display_unit",
            "Display units",
            adsk.core.DropDownStyles.TextListDropDownStyle,
        )
        for _uname in ("Millimeters (mm)", "Inches (in)", "Centimeters (cm)"):
            display_unit_in.listItems.add(_uname, _uname == _doc_unit_label)

        pick_feedback = cmd_inputs.addTextBoxCommandInput(
            "kst_pick_feedback",
            "Selection info",
            "(pick a location)",
            2,
            True,
        )

        constraints_box = cmd_inputs.addTextBoxCommandInput(
            "kst_constraints",
            "Constraints",
            "(none yet)",
            10,
            True,
        )

        # Run analysis without closing the dialog (OK will close the command).
        run_analysis_action = cmd_inputs.addBoolValueInput("kst_run_analysis", "Run Analysis", False, "", False)
        clear_viz_action = cmd_inputs.addBoolValueInput(
            "kst_clear_viz", "Clear visualization", False, "", False
        )
        # Hand off to the Optimization Wizard. Writes wizard_input.json from the
        # current constraint table and closes this dialog. Target constraint is
        # the one whose Edit Index points to (1-based).
        optimize_selected_action = cmd_inputs.addBoolValueInput(
            "kst_optimize_selected", "Optimize selected (→ Optimization Wizard)",
            False, "", False,
        )

        cmd_inputs.addTextBoxCommandInput(
            "kst_results",
            "Results",
            "(run analysis to see WTR/MRR/MTR/TOR)",
            4,
            True,
        )

        # Threshold slider: filter the all-motion arrows by normalized weakness.
        # 0 = show all motions, 1 = show only the weakest. Slider edits redraw
        # the cached analysis result without re-running the engine.
        motion_threshold_in = cmd_inputs.addFloatSliderCommandInput(
            "kst_motion_threshold",
            "Motion arrow threshold (0=all, 1=weakest only)",
            "",
            0.0,
            1.0,
            False,
        )
        try:
            motion_threshold_in.valueOne = 0.0
        except Exception:
            pass

        # ---- Helpers ----
        def _plane_force_type_from_ui():
            sel = plane_shape_in.selectedItem.name if plane_shape_in.selectedItem else "Auto (from face)"
            if sel.startswith("Rectangular"):
                return 1
            if sel.startswith("Circular"):
                return 2
            return None

        _DISPLAY_FACTORS = {
            "Millimeters (mm)": 1.0,
            "Inches (in)": 1.0 / 25.4,
            "Centimeters (cm)": 0.1,
        }
        _DISPLAY_SUFFIXES = {
            "Millimeters (mm)": "mm",
            "Inches (in)": "in",
            "Centimeters (cm)": "cm",
        }

        def _display_factor():
            return _DISPLAY_FACTORS.get(state["display_unit"], 1.0)

        def _display_suffix():
            return _DISPLAY_SUFFIXES.get(state["display_unit"], "mm")

        def _display_vec3(vec_str):
            """Convert a stored mm vec3 string to display units."""
            f = _display_factor()
            if f == 1.0:
                return vec_str
            try:
                vals = [float(x.strip()) for x in str(vec_str).replace(",", " ").split()[:3]]
                return "{:.4g}, {:.4g}, {:.4g}".format(vals[0] * f, vals[1] * f, vals[2] * f)
            except Exception:
                return vec_str

        def _display_val(mm_val):
            """Convert a single mm value to display units."""
            return mm_val * _display_factor()

        def _format_plane_detail_line(r, use_display_units=True):
            if (r.get("type") or "").strip() != "Plane":
                return ""
            su = _display_suffix() if use_display_units else "mm"
            conv = _display_val if use_display_units else (lambda v: v)
            try:
                pt = int(str(r.get("plane_type", "1")).strip())
            except Exception:
                pt = 1
            prop = (r.get("plane_prop") or "").strip()
            if pt == 1:
                parts = [float(x) for x in prop.replace(",", " ").split() if str(x).strip()]
                if len(parts) >= 8:
                    w, h = conv(parts[3]), conv(parts[7])
                    return f"\n   rectangular: width={w:.4g} {su}  height={h:.4g} {su}  (cpln_prop)"
                return f"\n   rectangular: prop={prop}"
            if pt == 2:
                parts = [float(x) for x in prop.replace(",", " ").split() if str(x).strip()]
                if len(parts) >= 1:
                    rad = conv(parts[0])
                    return f"\n   circular: radius={rad:.4g} {su}  diameter={2.0 * rad:.4g} {su}"
            return f"\n   plane_type={pt}  prop={prop}"

        def _parse_plane_manual_override(text):
            """Return (plane_type_int, plane_prop_str) or (None, None) if empty/invalid."""
            raw = (text or "").strip()
            if not raw:
                return None, None
            try:
                vals = [float(x.strip()) for x in raw.replace(",", " ").split() if str(x).strip()]
            except Exception:
                return None, None
            if len(vals) == 8:
                return 1, raw
            if len(vals) == 1:
                return 2, raw
            return None, None

        def _format_line_detail_line(r):
            if (r.get("type") or "").strip() != "Line":
                return ""
            try:
                L = _display_val(float(str(r.get("line_length", "0")).strip()))
                cdir = r.get("constraint_dir", "")
                return f"\n   length={L:.4g} {_display_suffix()}  constraint_dir=({cdir})"
            except Exception:
                return ""

        def _format_constraints_text(rows):
            if not rows:
                return "(none yet)"
            su = _display_suffix()
            lines = []
            for i, r in enumerate(rows, start=1):
                loc_disp = _display_vec3(r.get("location", ""))
                line = (
                    f"{i}. {r.get('cp_name','CP')}  {r.get('type','Point')}  "
                    f"loc=({loc_disp}) {su}  orient=({r.get('orientation','')})"
                )
                line += _format_plane_detail_line(r)
                line += _format_line_detail_line(r)
                lines.append(line)
            return "\n".join(lines)

        def _update_constraints_box():
            constraints_box.text = _format_constraints_text(state["constraints"])

        def _config_path():
            return os.path.join(state["output_dir"], "constraint_config.json")

        def _save_constraints_config():
            _ensure_output_dir()
            try:
                dlg = ui.createFileDialog()
                dlg.title = "Save Constraint Configuration"
                dlg.filter = "JSON files (*.json)"
                dlg.initialDirectory = state["output_dir"]
                dlg.initialFilename = "constraint_config.json"
                if dlg.showSave() != adsk.core.DialogResults.DialogOK:
                    return None
                path = dlg.filename
            except Exception:
                path = _config_path()
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "constraints": state["constraints"]}, f, indent=2)
            return path

        def _load_constraints_config():
            try:
                dlg = ui.createFileDialog()
                dlg.title = "Load Constraint Configuration"
                dlg.filter = "JSON files (*.json)"
                dlg.initialDirectory = state["output_dir"]
                if dlg.showOpen() != adsk.core.DialogResults.DialogOK:
                    return None
                path = dlg.filename
            except Exception:
                path = _config_path()
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            rows = payload.get("constraints", [])
            if not isinstance(rows, list):
                raise RuntimeError("Invalid constraint config format.")
            state["constraints"] = rows
            _update_constraints_box()
            try:
                import visualizer
                visualizer.draw_constraint_markers(app, state["constraints"])
                visualizer.clear_kst_weakest_constraint_arrows(app)
            except Exception:
                pass
            return path

        def _is_auto_name(value):
            v = (value or "").strip()
            return (
                v.startswith("CP")
                or v.startswith("C_point")
                or v.startswith("C_pin")
                or v.startswith("C_line")
                or v.startswith("C_plane")
            )

        def _next_cp_name(ctype):
            ctype = (ctype or "Point").strip()
            prefix_map = {
                "Point": "C_point",
                "Pin": "C_pin",
                "Line": "C_line",
                "Plane": "C_plane",
            }
            prefix = prefix_map.get(ctype, "C_point")
            type_count = sum(1 for r in state["constraints"] if (r.get("type") or "").strip() == ctype)
            return f"{prefix}{type_count + 1}"

        def _fmt_vec3(vec):
            if vec is None:
                return "0, 0, 0"
            try:
                return "{}, {}, {}".format(vec[0], vec[1], vec[2])
            except Exception:
                return "0, 0, 0"

        def _fmt_vec3_short(vec):
            if vec is None:
                return "0, 0, 0"
            try:
                return "{:.4g}, {:.4g}, {:.4g}".format(float(vec[0]), float(vec[1]), float(vec[2]))
            except Exception:
                return "0, 0, 0"

        def _fmt_vec3_display(vec):
            """Format a mm position tuple in current display units."""
            if vec is None:
                return "0, 0, 0"
            try:
                f = _display_factor()
                return "{:.4g}, {:.4g}, {:.4g}".format(vec[0] * f, vec[1] * f, vec[2] * f)
            except Exception:
                return "0, 0, 0"

        def _format_line_values_detail(values):
            if not values:
                return ""
            try:
                mid_txt = _fmt_vec3_display(values["midpoint"])
                length_txt = "{:.4g}".format(_display_val(float(values["length"])))
                w_txt = _fmt_vec3_short(values["line_dir"])
                n_txt = _fmt_vec3_short(values["constraint_dir"])
                return (
                    f"\nmid=({mid_txt}) {_display_suffix()}  L={length_txt} {_display_suffix()}"
                    f"\nw=({w_txt})  Nxyz=({n_txt})"
                )
            except Exception:
                return ""

        def _entity_point_kind(entity):
            if _is_fusion_entity(entity, "SketchPoint"):
                return "sketch vertex"
            if _is_fusion_entity(entity, "SketchLine"):
                return "sketch line midpoint"
            if _is_fusion_entity(entity, "ConstructionPlane"):
                return "plane origin"
            geom = getattr(entity, "geometry", None)
            if geom is not None and hasattr(geom, "startPoint") and hasattr(geom, "endPoint"):
                return "edge midpoint"
            return "point"

        def _parse_vec3(text):
            try:
                vals = [float(x.strip()) for x in str(text).replace(",", " ").split()[:3]]
                if len(vals) != 3:
                    return [0.0, 0.0, 1.0]
                return vals
            except Exception:
                return [0.0, 0.0, 1.0]

        def _vec3_to_str(v):
            return "{}, {}, {}".format(float(v[0]), float(v[1]), float(v[2]))

        def _apply_invert_to_row(row):
            if not row or not getattr(invert_dir, "value", False):
                return row
            out = dict(row)
            ori = _parse_vec3(out.get("orientation", "0, 0, 1"))
            out["orientation"] = _vec3_to_str([-ori[0], -ori[1], -ori[2]])
            if (out.get("type") or "").strip() == "Line":
                cdir = _parse_vec3(out.get("constraint_dir", "0, 0, 1"))
                out["constraint_dir"] = _vec3_to_str([-cdir[0], -cdir[1], -cdir[2]])
            return out

        _HELP_TEXTS = {
            ("Point", "Normal to Plane"): "Pick a <b>Location</b> (vertex including sketch vertex, edge midpoint, face point, sketch line midpoint, or origin plane) and a <b>face</b> for the orientation (normal direction), then click <b>Add Constraint</b>.",
            ("Point", "Along Line/Axis"): "Pick a <b>Location</b> (vertex including sketch vertex, edge midpoint, face point, sketch line midpoint, or origin plane) and an <b>edge or cylinder</b> for axis direction, then click <b>Add Constraint</b>.",
            ("Point", "Two Points"): "Click <b>Add Constraint</b> — a modal picker will open for two vertices defining the orientation direction.",
            ("Pin", ""): "Pick a <b>Location</b> (vertex including sketch vertex, edge midpoint, face point, sketch line midpoint, or origin plane) for the pin center and an <b>edge or cylindrical face</b> for the pin axis, then click <b>Add Constraint</b>.",
            ("Line", "Select Edge"): "Pick a <b>straight edge</b> that defines the line contact. Optionally pick a <b>Normal reference</b> face/edge for Nxyz, then click <b>Add Constraint</b>.",
            ("Line", "Two Points"): "Pick <b>Point 1</b> and <b>Point 2</b> (vertices or edge midpoints). Optionally pick a <b>Normal reference</b> face/edge for Nxyz, then click <b>Add Constraint</b>.",
            ("Line", "Manual Values"): "Enter midpoint, Wxyz, Nxyz, and length in mm. Wxyz and Nxyz are normalized and must be perpendicular.",
            ("Plane", ""): "Pick a <b>face</b> for the plane contact. Choose size mode below (Auto / Rectangular / Circular), then click <b>Add Constraint</b>.",
        }

        def _update_pick_feedback():
            try:
                ctype = type_in.selectedItem.name if type_in.selectedItem else "Point"
                su = _display_suffix()
                if ctype in ("Point", "Pin"):
                    loc_txt = "(none)"
                    ori_txt = "(none)"
                    if loc_sel.selectionCount > 0:
                        loc_txt = _fmt_vec3_display(_get_point_from_entity(loc_sel.selection(0).entity))
                    if orient_sel.selectionCount > 0:
                        ori_txt = _fmt_vec3_short(_get_normal_or_axis_from_entity(orient_sel.selection(0).entity))
                    pick_feedback.text = f"loc=({loc_txt}) {su}\norient=({ori_txt})"
                elif ctype == "Line":
                    line_method = orient_method_line.selectedItem.name if orient_method_line.selectedItem else "Select Edge"
                    if line_method == "Two Points":
                        p1_txt = "(none)"
                        p2_txt = "(none)"
                        p1_kind = "point"
                        p2_kind = "point"
                        detail_txt = ""
                        if pt1_sel.selectionCount > 0:
                            ent = pt1_sel.selection(0).entity
                            p1_txt = _fmt_vec3_display(_get_point_from_entity(ent))
                            p1_kind = _entity_point_kind(ent)
                        if pt2_sel.selectionCount > 0:
                            ent = pt2_sel.selection(0).entity
                            p2_txt = _fmt_vec3_display(_get_point_from_entity(ent))
                            p2_kind = _entity_point_kind(ent)
                        if pt1_sel.selectionCount > 0 and pt2_sel.selectionCount > 0:
                            nref = (
                                line_normal_ref_sel.selection(0).entity
                                if line_normal_ref_sel.selectionCount > 0
                                else None
                            )
                            vals = _line_constraint_from_two_points(
                                _get_point_from_entity(pt1_sel.selection(0).entity),
                                _get_point_from_entity(pt2_sel.selection(0).entity),
                                pt1_sel.selection(0).entity,
                                pt2_sel.selection(0).entity,
                                nref,
                            )
                            detail_txt = _format_line_values_detail(vals)
                        pick_feedback.text = (
                            f"pt1=({p1_txt}) {su} [{p1_kind}]\n"
                            f"pt2=({p2_txt}) {su} [{p2_kind}]{detail_txt}"
                        )
                    elif line_method == "Manual Values":
                        vals, err = _manual_line_constraint_from_values(
                            line_manual_midpoint.value,
                            line_manual_dir.value,
                            line_manual_normal.value,
                            line_manual_length.value,
                        )
                        if err:
                            pick_feedback.text = f"manual line: {err}"
                        else:
                            pick_feedback.text = "manual line OK" + _format_line_values_detail(vals)
                    else:
                        edge_txt = "(none)"
                        detail_txt = ""
                        if edge_sel.selectionCount > 0:
                            edge_ent = edge_sel.selection(0).entity
                            edge_txt = _fmt_vec3_display(_get_point_from_entity(edge_ent))
                            nref = (
                                line_normal_ref_sel.selection(0).entity
                                if line_normal_ref_sel.selectionCount > 0
                                else None
                            )
                            vals, err = _line_constraint_from_edge(edge_ent, nref)
                            detail_txt = f"\n{err}" if err else _format_line_values_detail(vals)
                        pick_feedback.text = f"edge midpoint=({edge_txt}) {su}{detail_txt}"
                elif ctype == "Plane":
                    face_txt = "(none)"
                    if face_sel.selectionCount > 0:
                        face_txt = _fmt_vec3_display(_get_point_from_entity(face_sel.selection(0).entity))
                    pick_feedback.text = f"face point=({face_txt}) {su}"
            except Exception:
                try:
                    pick_feedback.text = "(selection info unavailable)"
                except Exception:
                    pass

        def _configure_selection_filters_for_type():
            """Show/hide the correct selection inputs and update help text."""
            ctype = type_in.selectedItem.name if type_in.selectedItem else "Point"
            _step("configure_selection_filters", "START", ctype=ctype)

            # Hide everything first
            loc_sel.isVisible = False
            orient_sel.isVisible = False
            edge_sel.isVisible = False
            pt1_sel.isVisible = False
            pt2_sel.isVisible = False
            line_normal_ref_sel.isVisible = False
            line_manual_midpoint.isVisible = False
            line_manual_dir.isVisible = False
            line_manual_normal.isVisible = False
            line_manual_length.isVisible = False
            face_sel.isVisible = False
            orient_method_point.isVisible = False
            orient_method_line.isVisible = False
            try:
                plane_shape_in.isVisible = False
                plane_prop_manual.isVisible = False
            except Exception:
                pass

            orient_method_name = ""

            try:
                if ctype == "Point":
                    orient_method_point.isVisible = True
                    orient_method_name = orient_method_point.selectedItem.name if orient_method_point.selectedItem else "Normal to Plane"
                    loc_sel.isVisible = True
                    if orient_method_name == "Two Points":
                        orient_sel.isVisible = False
                    else:
                        orient_sel.isVisible = True
                elif ctype == "Pin":
                    loc_sel.isVisible = True
                    orient_sel.isVisible = True
                elif ctype == "Line":
                    orient_method_line.isVisible = True
                    orient_method_name = orient_method_line.selectedItem.name if orient_method_line.selectedItem else "Select Edge"
                    if orient_method_name == "Two Points":
                        pt1_sel.isVisible = True
                        pt2_sel.isVisible = True
                        line_normal_ref_sel.isVisible = True
                    elif orient_method_name == "Manual Values":
                        line_manual_midpoint.isVisible = True
                        line_manual_dir.isVisible = True
                        line_manual_normal.isVisible = True
                        line_manual_length.isVisible = True
                    else:
                        edge_sel.isVisible = True
                        line_normal_ref_sel.isVisible = True
                elif ctype == "Plane":
                    face_sel.isVisible = True
                    try:
                        plane_shape_in.isVisible = True
                        plane_prop_manual.isVisible = True
                    except Exception:
                        pass
            except Exception:
                _step("configure_selection_filters", "FAIL", ctype=ctype, orient_method=orient_method_name)
            else:
                _step("configure_selection_filters", "SUCCESS", ctype=ctype, orient_method=orient_method_name)

            # Update help text
            try:
                key = (ctype, orient_method_name)
                help_box.text = _HELP_TEXTS.get(key, _HELP_TEXTS.get((ctype, ""), "Set type, pick geometry, then Add Constraint."))
            except Exception:
                pass

        def _ensure_output_dir():
            try:
                os.makedirs(state["output_dir"], exist_ok=True)
            except Exception:
                pass

        def _write_input_json():
            _ensure_output_dir()
            _step("serialize_input_json", "START", constraints_count=len(state["constraints"]))
            logger.debug("Writing wizard_input.json to %s", state["output_dir"])
            point_contacts = []
            pins = []
            lines = []
            planes = []
            for r in state["constraints"]:
                try:
                    ctype = (r.get("type") or "Point").strip()
                    loc = [float(x.strip()) for x in (r.get("location") or "").replace(",", " ").split()[:3]]
                    ori = [float(x.strip()) for x in (r.get("orientation") or "").replace(",", " ").split()[:3]]
                    if len(loc) != 3 or len(ori) != 3:
                        continue
                    if ctype == "Point":
                        point_contacts.append(loc + ori)
                    elif ctype == "Pin":
                        pins.append(loc + ori)
                    elif ctype == "Line":
                        # Expect optional constraint_dir and line_length.
                        try:
                            cdir_vals = [
                                float(x.strip())
                                for x in (r.get("constraint_dir") or r.get("orientation") or "").replace(",", " ").split()[:3]
                            ]
                            if len(cdir_vals) != 3:
                                cdir_vals = ori
                        except Exception:
                            cdir_vals = ori
                        try:
                            length = float(str(r.get("line_length", "0")).strip())
                        except Exception:
                            length = 0.0
                        lines.append(loc + ori + cdir_vals + [length])
                    elif ctype == "Plane":
                        try:
                            ptype = int(str(r.get("plane_type", "1")).strip())
                        except Exception:
                            ptype = 1
                        try:
                            prop_vals = [
                                float(x.strip())
                                for x in (r.get("plane_prop") or "").replace(",", " ").split()
                                if x.strip()
                            ]
                        except Exception:
                            prop_vals = []
                        planes.append(loc + ori + [ptype] + prop_vals)
                        logger.debug(
                            "Plane row: loc=%s ori=%s type=%s prop=%s",
                            r.get("location"),
                            r.get("orientation"),
                            ptype,
                            prop_vals,
                        )
                except Exception as exc:
                    logger.exception("Failed to serialize constraint row %s: %s", r, exc)
                    continue
            data = {
                "version": 2,
                "point_contacts": point_contacts,
                "pins": pins,
                "lines": lines,
                "planes": planes,
            }
            in_path = os.path.join(state["output_dir"], "wizard_input.json")
            try:
                with open(in_path, "w") as f:
                    json.dump(data, f, indent=2)
                logger.info("Wrote wizard_input.json with %d constraints", len(state["constraints"]))
                _step(
                    "serialize_input_json",
                    "SUCCESS",
                    wizard_input=in_path,
                    point_contacts=len(point_contacts),
                    pins=len(pins),
                    lines=len(lines),
                    planes=len(planes),
                )
            except Exception as exc:
                logger.exception("Failed to write wizard_input.json: %s", exc)
                _step("serialize_input_json", "FAIL", error=str(exc))
                raise
            return in_path

        def _run_external_analysis(in_path):
            _step("external_analysis", "START", in_path=in_path, wizard_script=state["wizard_script"])
            if not os.path.isfile(state["wizard_script"]):
                tried = "\n".join(state.get("wizard_script_candidates") or [state["wizard_script"]])
                msg = f"Missing external script: {state['wizard_script']}\nTried:\n{tried}"
                logger.error(msg)
                _step("external_analysis", "FAIL", error=msg)
                raise RuntimeError(msg)

            out_path = os.path.join(state["output_dir"], "results_wizard.txt")
            stdout_path = out_path + ".stdout.txt"
            stderr_path = out_path + ".stderr.txt"
            state["out_path"] = out_path
            state["last_stdout"] = ""
            state["last_stderr"] = ""
            state.pop("last_error", None)

            # Clean up stale result files from previous runs to avoid rendering
            # stale visualization arrows or showing old results on failure.
            detail_path = os.path.join(state["output_dir"], "results_wizard_detailed.json")
            for path in (out_path, detail_path, stdout_path, stderr_path):
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass

            # Try multiple Python executables.
            # Note: when running inside Fusion, `sys.executable` can be `Fusion360.exe`
            # (not an actual python interpreter). So we only use it if it looks python-ish.
            timeout_s = 120

            def _looks_like_python(exec_path):
                name = os.path.basename(str(exec_path)).lower()
                return (
                    name.startswith("python")
                    or name.endswith("python.exe")
                    or "python" in name
                    or name == "py.exe"
                )

            python_candidates = []
            # Prefer bundled Python (standalone install).
            _bundled_py = os.path.join(_ADDIN_DIR, "python", "python.exe")
            if os.path.isfile(_bundled_py):
                python_candidates.append(_bundled_py)
            # On Windows, `py` is often the most reliable launcher.
            python_candidates.append("py")
            python_candidates.extend(["python3", "python"])
            if _looks_like_python(sys.executable):
                python_candidates.append(sys.executable)

            last_error = None
            creation_flags = 0
            if sys.platform == "win32":
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            def _fire_completion_event():
                if state.get("completion_event_registered"):
                    try:
                        app.fireCustomEvent(state["completion_event_id"], "")
                    except Exception:
                        pass

            def _bg_run():
                last_error_local = last_error
                launched_proc = None
                launched_py = None

                for py_exec in python_candidates:
                    cmdline = [py_exec, state["wizard_script"], in_path, out_path]
                    # Pass --units when the Fusion document is in inches so the
                    # analysis script can compare against inch-scale reference data.
                    if state.get("display_unit") == "Inches (in)":
                        cmdline.extend(["--units", "inches"])
                    logger.info("Running external analysis: %s", " ".join(cmdline))
                    _step("external_analysis_python_attempt", "START", python=py_exec)

                    # Run dependency preflight off the Fusion UI thread so
                    # slow SciPy imports cannot make the dialog unresponsive.
                    try:
                        preflight = subprocess.run(
                            [py_exec, "-c", "import numpy, scipy"],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            creationflags=creation_flags,
                            text=True,
                            timeout=15,
                        )
                    except FileNotFoundError:
                        _step(
                            "external_analysis_python_attempt",
                            "SKIP",
                            python=py_exec,
                            reason="FileNotFoundError",
                        )
                        continue
                    except subprocess.TimeoutExpired:
                        last_error_local = f"Python dependency preflight timed out for {py_exec}."
                        _step(
                            "external_analysis_python_attempt",
                            "SKIP",
                            python=py_exec,
                            reason=last_error_local,
                        )
                        continue
                    except Exception as exc:
                        last_error_local = str(exc)
                        _step(
                            "external_analysis_python_attempt",
                            "FAIL",
                            python=py_exec,
                            error=last_error_local,
                        )
                        continue

                    if preflight.returncode != 0:
                        stderr = (preflight.stderr or "").strip()
                        stdout = (preflight.stdout or "").strip()
                        msg = stderr or stdout or f"dependency preflight exit code {preflight.returncode}"
                        last_error_local = msg
                        _step(
                            "external_analysis_python_attempt",
                            "SKIP",
                            python=py_exec,
                            reason="dependency preflight failed",
                            error=msg[:2000],
                        )
                        continue

                    try:
                        proc = subprocess.Popen(
                            cmdline,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            creationflags=creation_flags,
                            text=True,
                        )
                    except FileNotFoundError:
                        _step(
                            "external_analysis_python_attempt",
                            "SKIP",
                            python=py_exec,
                            reason="FileNotFoundError",
                        )
                        continue
                    except Exception as exc:
                        _step("external_analysis_python_attempt", "FAIL", python=py_exec, error=str(exc))
                        last_error_local = str(exc)
                        continue

                    launched_proc = proc
                    launched_py = py_exec
                    state["subprocess"] = proc
                    break

                if launched_proc is None:
                    state["analysis_running"] = False
                    state["last_error"] = last_error_local or "No Python interpreter found for analysis runner."
                    _fire_completion_event()
                    return

                timeout_msg = None
                try:
                    out, err = launched_proc.communicate(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    launched_proc.kill()
                    try:
                        out, err = launched_proc.communicate(timeout=5)
                    except Exception:
                        out = ""
                        err = ""
                    timeout_msg = f"Timed out after {timeout_s}s.\n{err or ''}"
                except Exception:
                    out = ""
                    err = ""

                state["last_stdout"] = out or ""
                state["last_stderr"] = timeout_msg or err or ""
                try:
                    with open(stdout_path, "w", encoding="utf-8") as f:
                        f.write(out or "")
                except Exception:
                    pass
                try:
                    with open(stderr_path, "w", encoding="utf-8") as f:
                        f.write(err or "")
                except Exception:
                    pass

                rc = launched_proc.returncode
                out_exists = os.path.isfile(out_path)
                out_size = os.path.getsize(out_path) if out_exists else 0
                if rc == 0 and out_exists and out_size > 0:
                    logger.info(
                        "External analysis completed successfully, wrote %s (python=%s)",
                        out_path,
                        launched_py,
                    )
                    _step(
                        "external_analysis_python_attempt",
                        "SUCCESS",
                        python=launched_py,
                        out_path=out_path,
                        out_size=out_size,
                    )
                else:
                    stderr = (err or "").strip()
                    stdout = (out or "").strip()
                    msg = stderr or stdout or f"exit code {rc}"
                    last_error_local = (
                        f"Subprocess returned 0 but output was missing/empty: {out_path} "
                        f"(python={launched_py})"
                        if rc == 0
                        else msg
                    )
                    logger.error("External analysis failed (code %s) with %s: %s", rc, launched_py, msg)
                    _step(
                        "external_analysis_python_attempt",
                        "FAIL",
                        python=launched_py,
                        returncode=rc,
                        error=msg[:2000],
                    )
                    state["last_error"] = last_error_local

                state["analysis_running"] = False
                _fire_completion_event()

            state["analysis_running"] = True
            t = threading.Thread(target=_bg_run, daemon=True)
            t.start()
            return out_path

        def _update_results_box_from_file(path):
            _step("update_results_box", "START", path=path)
            try:
                if not os.path.isfile(path):
                    _step("update_results_box", "FAIL", path=path, error="file missing")
                    cmd_inputs.itemById("kst_results").text = f"(missing results file: {path})"
                    return
                out_size = os.path.getsize(path)
                _step("update_results_box", "START", path=path, out_size=out_size)
                with open(path) as f:
                    lines = f.read().strip().splitlines()
                if len(lines) >= 2:
                    parts = lines[1].split("\t")
                    if len(parts) >= 4:
                        maybe_error_line = lines[2] if len(lines) >= 3 else ""
                        cmd_inputs.itemById("kst_results").text = (
                            f"WTR={parts[0]}\nMRR={parts[1]}\nMTR={parts[2]}\nTOR={parts[3]}\n\n{path}"
                        )
                        if maybe_error_line.startswith("ERROR"):
                            cmd_inputs.itemById("kst_results").text = (
                                cmd_inputs.itemById("kst_results").text + f"\n\n{maybe_error_line}"
                            )
                        _step("update_results_box", "SUCCESS", path=path)
                        return
                _step("update_results_box", "SKIP", reason="Could not parse results", path=path)
                cmd_inputs.itemById("kst_results").text = f"(wrote {path}, but could not parse results)"
            except Exception as e:
                _step("update_results_box", "FAIL", error=str(e), path=path)
                cmd_inputs.itemById("kst_results").text = f"Failed to read results: {e}"

        def _on_analysis_completed(out_path):
            """Update UI after external analysis finishes (runs on Fusion main thread)."""
            _update_results_box_from_file(out_path)

            # If the external analysis produced a detailed sidecar JSON,
            # render one weakest-resistance motion arrow per constraint.
            detail_path = os.path.join(state["output_dir"], "results_wizard_detailed.json")
            if os.path.isfile(detail_path):
                try:
                    with open(detail_path, "r", encoding="utf-8") as f:
                        detail = json.load(f)
                except Exception as e:
                    logger.exception("Failed to load detailed JSON: %s", e)
                    detail = {}

                if (
                    isinstance(detail, dict)
                    and detail.get("success")
                    and detail.get("Ri") is not None
                    and detail.get("mot_all") is not None
                    and detail.get("constraints")
                ):
                    Ri = detail["Ri"]
                    mot_all = detail["mot_all"]
                    constraints_detail = detail["constraints"]

                    n_motions = len(Ri)
                    n_constraints = len(constraints_detail)
                    if n_motions > 0 and n_constraints > 0:
                        weakest_arrows = []
                        for j in range(n_constraints):
                            best_i = 0
                            best_val = None
                            for i in range(n_motions):
                                row = Ri[i]
                                if not row or j >= len(row):
                                    continue
                                v = row[j]
                                try:
                                    vf = float(v)
                                except Exception:
                                    continue
                                if best_val is None or vf > best_val:
                                    best_val = vf
                                    best_i = i

                            best_val_f = float(best_val) if best_val is not None else 0.0

                            c = constraints_detail[j]
                            loc = c.get("location") or [0.0, 0.0, 0.0]
                            # mot_all layout: [omu(3), mu(3), rho(3), h]
                            # For finite-pitch motions the axis is omu (indices 0:3).
                            # For pure translation (omu ~ 0) the direction is mu (indices 3:6).
                            direction = [0.0, 0.0, 1.0]
                            if 0 <= best_i < len(mot_all):
                                mrow = mot_all[best_i]
                                if mrow and len(mrow) >= 10:
                                    omu = mrow[0:3]
                                    mu = mrow[3:6]
                                    omu_norm = (omu[0]**2 + omu[1]**2 + omu[2]**2) ** 0.5
                                    if omu_norm < 1e-12:
                                        direction = mu
                                    else:
                                        direction = omu
                                elif mrow and len(mrow) >= 6:
                                    direction = mrow[3:6]

                            dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
                            mag = (dx * dx + dy * dy + dz * dz) ** 0.5
                            if mag < 1e-12:
                                # Fallback: use the constraint's orientation.
                                ori = c.get("orientation") or [0.0, 0.0, 1.0]
                                dx, dy, dz = float(ori[0]), float(ori[1]), float(ori[2])
                                mag = (dx * dx + dy * dy + dz * dz) ** 0.5
                                if mag < 1e-12:
                                    dx, dy, dz = 0.0, 0.0, 1.0
                                    mag = 1.0

                            direction = [dx / mag, dy / mag, dz / mag]
                            weakest_arrows.append(
                                {"location": loc, "direction": direction, "strength": best_val_f}
                            )

                        try:
                            import visualizer
                            # Constraint markers (re-add after clear_kst_graphics).
                            visualizer.draw_constraint_markers(app, state["constraints"])
                            # Per-constraint weakest arrow overlay.
                            visualizer.draw_constraint_weakest_arrows(app, weakest_arrows)
                        except Exception as e:
                            logger.exception("Weakest constraint arrows failed: %s", e)

                    # Cache the all-motions data so the threshold
                    # slider can redraw without re-running analysis.
                    state["last_motion_data"] = {
                        "Ri": Ri,
                        "mot_all": mot_all,
                    }
                    try:
                        import visualizer

                        thr = 0.0
                        try:
                            thr = float(motion_threshold_in.valueOne)
                        except Exception:
                            pass
                        n_drawn = visualizer.draw_all_motions(
                            app, state["last_motion_data"], threshold=thr
                        )
                        logger.info("draw_all_motions returned %d arrows", n_drawn)
                    except Exception as e:
                        logger.exception("All-motions arrows failed: %s", e)
                else:
                    logger.warning(
                        "Detailed JSON missing required fields: success=%s has_Ri=%s has_mot_all=%s has_constraints=%s",
                        detail.get("success"), "Ri" in detail, "mot_all" in detail, "constraints" in detail
                    )

            last_error = state.get("last_error")
            if last_error:
                _step("run_analysis_in_dialog", "FAIL", out_path=out_path, error=last_error)
                cmd_inputs.itemById("kst_results").text = f"Analysis failed: {last_error}"
            else:
                _step("run_analysis_in_dialog", "SUCCESS", out_path=out_path)

        # ---- Custom event for async analysis completion ----
        completion_custom_event = None
        state["completion_event_registered"] = False
        try:
            completion_custom_event = app.registerCustomEvent(completion_event_id)
        except Exception as e:
            logger.warning("Failed to register custom completion event: %s", e)
            completion_custom_event = None

        if completion_custom_event:
            state["completion_event_registered"] = True
            class _CompletionEventHandler(adsk.core.CustomEventHandler):
                def __init__(self):
                    super().__init__()

                def notify(self, args):
                    try:
                        out_path = state.get("out_path")
                        if out_path:
                            _on_analysis_completed(out_path)
                    except Exception as e:
                        logger.exception("Completion event handler failed: %s", e)

            completion_handler = _CompletionEventHandler()
            completion_custom_event.add(completion_handler)
            cls._handlers.append(completion_handler)

        # ---- Event handlers ----
        # Configure filters once based on the default type.
        _configure_selection_filters_for_type()
        class _InputChangedHandler(adsk.core.InputChangedEventHandler):
            def __init__(self):
                super().__init__()

            def notify(self, event_args):
                try:
                    changed = event_args.input
                    if not changed:
                        return

                    if changed.id in (
                        "kst_loc",
                        "kst_orient",
                        "kst_edge",
                        "kst_pt1",
                        "kst_pt2",
                        "kst_line_normal_ref",
                        "kst_line_manual_midpoint",
                        "kst_line_manual_dir",
                        "kst_line_manual_normal",
                        "kst_line_manual_length",
                        "kst_face",
                    ):
                        _update_pick_feedback()
                        return

                    if changed.id in ("kst_cp_type", "kst_orient_method_point", "kst_orient_method_line"):
                        if changed.id == "kst_cp_type":
                            _configure_selection_filters_for_type()
                            if _is_auto_name(name_in.value):
                                new_type = type_in.selectedItem.name if type_in.selectedItem else "Point"
                                name_in.value = _next_cp_name(new_type)
                            _update_pick_feedback()
                            return

                        _configure_selection_filters_for_type()
                        _update_pick_feedback()
                        return

                    if changed.id == "kst_add" and getattr(add_action, "value", False):
                        add_action.value = False
                        ctype = type_in.selectedItem.name if type_in.selectedItem else "Point"
                        cp_name = (name_in.value or "").strip() or _next_cp_name(ctype)
                        _step(
                            "ui_add_constraint",
                            "START",
                            ctype=ctype,
                            cp_name=cp_name,
                            orient_method=orient_method_point.selectedItem.name if orient_method_point.isVisible and orient_method_point.selectedItem else (orient_method_line.selectedItem.name if orient_method_line.isVisible and orient_method_line.selectedItem else None),
                        )

                        # Per-type handling
                        if ctype == "Point":
                            method = orient_method_point.selectedItem.name if orient_method_point.selectedItem else "Normal to Plane"
                            if method == "Two Points":
                                origin_str, direction_str = _pick_two_vertices_for_line(app)
                                if not origin_str or not direction_str:
                                    _step("ui_add_constraint", "SKIP", ctype=ctype, cp_name=cp_name, reason="Two-point orientation cancelled")
                                    ui.messageBox("Two-point orientation cancelled or invalid.")
                                    return
                                loc_str = origin_str
                                orient_str = direction_str
                            else:
                                try:
                                    loc_ent = loc_sel.selection(0).entity
                                    orient_ent = orient_sel.selection(0).entity
                                except Exception:
                                    _step("ui_add_constraint", "SKIP", ctype=ctype, cp_name=cp_name, reason="Missing location or orientation selection")
                                    ui.messageBox("Pick both Location and Orientation before adding.")
                                    return
                                orient_geom = getattr(orient_ent, "geometry", None)
                                if method == "Normal to Plane":
                                    if orient_geom is None or not hasattr(orient_geom, "normal"):
                                        _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Normal-to-plane missing face normal")
                                        ui.messageBox("Normal to Plane requires selecting a face (for the face normal).")
                                        return
                                elif method == "Along Line/Axis":
                                    axis_dir = _try_get_axis_dir_from_entity(orient_ent)
                                    if axis_dir is None:
                                        _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Along-line missing axis geometry")
                                        ui.messageBox("Along Line/Axis requires selecting an edge/face that has an axis (straight edge, circular edge, or cylindrical face).")
                                        return
                                pt = _get_point_from_entity(loc_ent)
                                if pt is None:
                                    _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Could not extract point from selected entity")
                                    ui.messageBox("Could not extract a point from the selected location entity.")
                                    return
                                if method == "Along Line/Axis":
                                    # Reuse the validated axis direction from above (avoid a second
                                    # unsecured call that could return None).
                                    normal = axis_dir
                                    if normal is None:
                                        _step(
                                            "ui_add_constraint",
                                            "FAIL",
                                            ctype=ctype,
                                            cp_name=cp_name,
                                            reason="Along-line missing axis geometry (recheck)",
                                        )
                                        ui.messageBox(
                                            "Along Line/Axis requires selecting an edge/face that has an axis (straight edge, circular edge, or cylindrical face)."
                                        )
                                        return
                                else:
                                    normal = _get_normal_or_axis_from_entity(orient_ent)
                                loc_str = "{}, {}, {}".format(pt[0], pt[1], pt[2])
                                orient_str = "{}, {}, {}".format(normal[0], normal[1], normal[2])

                            row = {
                                "cp_name": cp_name,
                                "type": ctype,
                                "location": loc_str,
                                "orientation": orient_str,
                            }

                        elif ctype == "Pin":
                            try:
                                loc_ent = loc_sel.selection(0).entity
                                orient_ent = orient_sel.selection(0).entity
                            except Exception:
                                _step("ui_add_constraint", "SKIP", ctype=ctype, cp_name=cp_name, reason="Missing pin location or axis selection")
                                ui.messageBox("For a Pin, pick a vertex (location) and an edge (line/circle) or cylindrical face (axis).")
                                return
                            axis = _try_get_axis_dir_from_entity(orient_ent)
                            if axis is None:
                                _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Pin axis missing axis geometry")
                                ui.messageBox("For a Pin, select geometry that defines an axis (straight edge, circular edge, or cylindrical face).")
                                return
                            pt = _get_point_from_entity(loc_ent)
                            if pt is None:
                                _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Could not extract point from selected entity")
                                ui.messageBox("Could not extract a point from the selected location entity.")
                                return
                            row = {
                                "cp_name": cp_name,
                                "type": ctype,
                                "location": "{}, {}, {}".format(pt[0], pt[1], pt[2]),
                                "orientation": "{}, {}, {}".format(axis[0], axis[1], axis[2]),
                            }

                        elif ctype == "Line":
                            line_method = orient_method_line.selectedItem.name if orient_method_line.selectedItem else "Select Edge"
                            if line_method == "Manual Values":
                                line_vals, err = _manual_line_constraint_from_values(
                                    line_manual_midpoint.value,
                                    line_manual_dir.value,
                                    line_manual_normal.value,
                                    line_manual_length.value,
                                )
                                if err:
                                    _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason=err)
                                    ui.messageBox(err)
                                    return
                                row = _line_constraint_row_from_values(cp_name, line_vals)
                            elif line_method == "Two Points":
                                try:
                                    v1_ent = pt1_sel.selection(0).entity
                                    v2_ent = pt2_sel.selection(0).entity
                                except Exception:
                                    _step("ui_add_constraint", "SKIP", ctype=ctype, cp_name=cp_name, reason="Missing picks for two-point Line")
                                    ui.messageBox("Pick Point 1 and Point 2 before adding a two-point Line constraint.")
                                    return
                                normal_ref_ent = (
                                    line_normal_ref_sel.selection(0).entity
                                    if line_normal_ref_sel.selectionCount > 0
                                    else None
                                )
                                line_vals = _line_constraint_from_two_points(
                                    _get_point_from_entity(v1_ent),
                                    _get_point_from_entity(v2_ent),
                                    v1_ent,
                                    v2_ent,
                                    normal_ref_ent,
                                )
                                if line_vals is None:
                                    _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Two vertices too close for Line")
                                    ui.messageBox("Could not extract coordinates or selected points are too close together.")
                                    return
                                row = _line_constraint_row_from_values(cp_name, line_vals)
                            else:
                                try:
                                    loc_ent = edge_sel.selection(0).entity
                                except Exception:
                                    _step("ui_add_constraint", "SKIP", ctype=ctype, cp_name=cp_name, reason="Missing line edge selection")
                                    ui.messageBox("For a Line, pick a Contact edge to define the contact.")
                                    return
                                normal_ref_ent = (
                                    line_normal_ref_sel.selection(0).entity
                                    if line_normal_ref_sel.selectionCount > 0
                                    else None
                                )
                                line_vals, err = _line_constraint_from_edge(loc_ent, normal_ref_ent)
                                if err:
                                    _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason=err)
                                    ui.messageBox(err)
                                    return
                                row = _line_constraint_row_from_values(cp_name, line_vals)

                        elif ctype == "Plane":
                            try:
                                loc_ent = face_sel.selection(0).entity
                            except Exception:
                                _step("ui_add_constraint", "SKIP", ctype=ctype, cp_name=cp_name, reason="Missing plane face selection")
                                ui.messageBox("For a Plane, pick a Contact face to define the contact.")
                                return
                            pt = _get_point_from_entity(loc_ent)
                            if pt is None:
                                _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Could not extract point from selected face")
                                ui.messageBox("Could not extract a point from the selected face.")
                                return
                            normal = _get_normal_or_axis_from_entity(loc_ent)
                            loc_str = "{}, {}, {}".format(pt[0], pt[1], pt[2])
                            orient_str = "{}, {}, {}".format(normal[0], normal[1], normal[2])
                            manual_txt = (plane_prop_manual.value or "").strip()
                            pt_override, _prop_ok = _parse_plane_manual_override(manual_txt)
                            if manual_txt:
                                if pt_override is None:
                                    _step(
                                        "ui_add_constraint",
                                        "FAIL",
                                        ctype=ctype,
                                        cp_name=cp_name,
                                        reason="Invalid plane_prop override",
                                    )
                                    ui.messageBox(
                                        "Plane prop override must be 8 numbers (rectangular: "
                                        "ux,uy,uz,xlen,vx,vy,vz,ylen) or 1 number (circular radius), mm."
                                    )
                                    return
                                plane_type, plane_prop = pt_override, manual_txt
                            else:
                                plane_type, plane_prop = _get_plane_properties_from_face(
                                    loc_ent, force_type=_plane_force_type_from_ui()
                                )
                            row = {
                                "cp_name": cp_name,
                                "type": ctype,
                                "location": loc_str,
                                "orientation": orient_str,
                                "plane_type": plane_type,
                                "plane_prop": plane_prop,
                                "plane_size_mode": (
                                    plane_shape_in.selectedItem.name
                                    if plane_shape_in.selectedItem
                                    else "Auto (from face)"
                                ),
                            }
                        else:
                            _step("ui_add_constraint", "FAIL", ctype=ctype, cp_name=cp_name, reason="Unknown constraint type")
                            ui.messageBox(f"Unknown constraint type: {ctype}")
                            return

                        row = _apply_invert_to_row(row)
                        state["constraints"].append(row)
                        _step("ui_add_constraint", "SUCCESS", ctype=ctype, cp_name=cp_name, constraints_total=len(state["constraints"]), row=row)
                        _update_constraints_box()

                        # Visual feedback
                        try:
                            import visualizer
                            visualizer.draw_constraint_markers(app, state["constraints"])
                            visualizer.clear_kst_weakest_constraint_arrows(app)
                        except Exception:
                            pass

                        # Prepare next name and clear picks
                        name_in.value = _next_cp_name(ctype)
                        try:
                            for _sel in (
                                loc_sel,
                                orient_sel,
                                edge_sel,
                                pt1_sel,
                                pt2_sel,
                                line_normal_ref_sel,
                                face_sel,
                            ):
                                if _sel.isVisible and _sel.selectionCount > 0:
                                    _sel.clearSelection()
                        except Exception:
                            pass
                        _update_pick_feedback()

                    elif changed.id == "kst_update" and getattr(update_action, "value", False):
                        update_action.value = False
                        if not state["constraints"]:
                            ui.messageBox("No constraints to update.")
                            return
                        try:
                            idx = int((edit_index_in.value or "1").strip()) - 1
                        except Exception:
                            ui.messageBox("Edit Index must be an integer.")
                            return
                        if idx < 0 or idx >= len(state["constraints"]):
                            ui.messageBox(f"Edit Index must be between 1 and {len(state['constraints'])}.")
                            return
                        existing = dict(state["constraints"][idx])
                        ctype = type_in.selectedItem.name if type_in.selectedItem else existing.get("type", "Point")
                        cp_name = (name_in.value or "").strip() or existing.get("cp_name", _next_cp_name(ctype))
                        row = dict(existing)
                        row["cp_name"] = cp_name
                        row["type"] = ctype
                        try:
                            if ctype in ("Point", "Pin"):
                                if loc_sel and loc_sel.selectionCount > 0:
                                    pt = _get_point_from_entity(loc_sel.selection(0).entity)
                                    row["location"] = _fmt_vec3(pt)
                                if ctype == "Point" and orient_method_point.selectedItem and orient_method_point.selectedItem.name == "Two Points":
                                    origin_str, direction_str = _pick_two_vertices_for_line(app)
                                    if origin_str and direction_str:
                                        row["location"] = origin_str
                                        row["orientation"] = direction_str
                                elif orient_sel and orient_sel.selectionCount > 0:
                                    orient_ent = orient_sel.selection(0).entity
                                    if ctype == "Pin":
                                        axis = _try_get_axis_dir_from_entity(orient_ent)
                                        if axis is not None:
                                            row["orientation"] = _fmt_vec3(axis)
                                    else:
                                        row["orientation"] = _fmt_vec3(_get_normal_or_axis_from_entity(orient_ent))
                            elif ctype == "Line":
                                line_method = orient_method_line.selectedItem.name if orient_method_line.selectedItem else "Select Edge"
                                if line_method == "Manual Values":
                                    line_vals, err = _manual_line_constraint_from_values(
                                        line_manual_midpoint.value,
                                        line_manual_dir.value,
                                        line_manual_normal.value,
                                        line_manual_length.value,
                                    )
                                    if err:
                                        ui.messageBox(err)
                                        return
                                    row.update(_line_constraint_row_from_values(cp_name, line_vals))
                                elif line_method == "Two Points":
                                    if (pt1_sel.selectionCount > 0 and
                                            pt2_sel.selectionCount > 0):
                                        v1_ent = pt1_sel.selection(0).entity
                                        v2_ent = pt2_sel.selection(0).entity
                                        normal_ref_ent = (
                                            line_normal_ref_sel.selection(0).entity
                                            if line_normal_ref_sel.selectionCount > 0
                                            else None
                                        )
                                        line_vals = _line_constraint_from_two_points(
                                            _get_point_from_entity(v1_ent),
                                            _get_point_from_entity(v2_ent),
                                            v1_ent,
                                            v2_ent,
                                            normal_ref_ent,
                                        )
                                        if line_vals is None:
                                            ui.messageBox("Could not extract coordinates or selected points are too close together.")
                                            return
                                        row.update(_line_constraint_row_from_values(cp_name, line_vals))
                                else:
                                    if edge_sel.selectionCount > 0:
                                        loc_ent = edge_sel.selection(0).entity
                                        normal_ref_ent = (
                                            line_normal_ref_sel.selection(0).entity
                                            if line_normal_ref_sel.selectionCount > 0
                                            else None
                                        )
                                        line_vals, err = _line_constraint_from_edge(loc_ent, normal_ref_ent)
                                        if err:
                                            ui.messageBox(err)
                                            return
                                        row.update(_line_constraint_row_from_values(cp_name, line_vals))
                            elif ctype == "Plane":
                                if face_sel.selectionCount > 0:
                                    loc_ent = face_sel.selection(0).entity
                                    pt = _get_point_from_entity(loc_ent)
                                    normal = _get_normal_or_axis_from_entity(loc_ent)
                                    manual_txt = (plane_prop_manual.value or "").strip()
                                    pt_override, _ok = _parse_plane_manual_override(manual_txt)
                                    if manual_txt:
                                        if pt_override is None:
                                            ui.messageBox(
                                                "Plane prop override must be 8 numbers (rectangular) "
                                                "or 1 number (radius), mm."
                                            )
                                            return
                                        plane_type, plane_prop = pt_override, manual_txt
                                    else:
                                        plane_type, plane_prop = _get_plane_properties_from_face(
                                            loc_ent, force_type=_plane_force_type_from_ui()
                                        )
                                    row["location"] = _fmt_vec3(pt)
                                    row["orientation"] = _fmt_vec3(normal)
                                    row["plane_type"] = plane_type
                                    row["plane_prop"] = plane_prop
                                    row["plane_size_mode"] = (
                                        plane_shape_in.selectedItem.name
                                        if plane_shape_in.selectedItem
                                        else "Auto (from face)"
                                    )
                        except Exception as e:
                            _step("ui_update_constraint", "FAIL", error=str(e))
                            ui.messageBox(f"Geometry extraction failed; keeping previous values.\n{e}")
                        row = _apply_invert_to_row(row)
                        state["constraints"][idx] = row
                        _update_constraints_box()
                        try:
                            import visualizer
                            visualizer.draw_constraint_markers(app, state["constraints"])
                            visualizer.clear_kst_weakest_constraint_arrows(app)
                        except Exception:
                            pass
                        _update_pick_feedback()

                    elif changed.id == "kst_save_cfg" and getattr(save_cfg_action, "value", False):
                        save_cfg_action.value = False
                        try:
                            path = _save_constraints_config()
                            if path:
                                ui.messageBox(f"Saved config:\n{path}")
                        except Exception as e:
                            ui.messageBox(f"Failed to save config: {e}")

                    elif changed.id == "kst_load_cfg" and getattr(load_cfg_action, "value", False):
                        load_cfg_action.value = False
                        try:
                            path = _load_constraints_config()
                            if path:
                                ui.messageBox(f"Loaded config:\n{path}")
                        except Exception as e:
                            ui.messageBox(f"Failed to load config: {e}")

                    elif changed.id == "kst_run_analysis" and getattr(run_analysis_action, "value", False):
                        # Momentary button behavior
                        run_analysis_action.value = False

                        if not state["constraints"]:
                            _step("run_analysis_in_dialog", "SKIP", reason="No constraints")
                            ui.messageBox("Add at least one constraint before running analysis.")
                            return

                        if len(state["constraints"]) < 7:
                            _step("run_analysis_in_dialog", "SKIP", reason="Fewer than 7 constraints")
                            ui.messageBox(
                                "KST analysis requires at least 7 contact constraints "
                                f"(currently {len(state['constraints'])}). Add more constraints before running analysis."
                            )
                            return

                        # Clear ALL stale KST graphics (arrows from prior runs)
                        # so the viewport reflects only the upcoming analysis.
                        try:
                            import visualizer
                            visualizer.clear_kst_graphics(app)
                        except Exception:
                            pass

                        # Pre-run summary: let the user verify that constraint picks are correct.
                        _step("run_analysis_in_dialog", "START", constraints_total=len(state["constraints"]))
                        summary_lines = []
                        for i, r in enumerate(state["constraints"], start=1):
                            cp_name = r.get("cp_name", "")
                            ctype = r.get("type", "Point")
                            loc = r.get("location", "")
                            ori = r.get("orientation", "")
                            line = f"{i}. {cp_name} [{ctype}] loc=({loc}) mm  orient=({ori})"
                            line += _format_plane_detail_line(r, use_display_units=False)
                            summary_lines.append(line)
                        summary_text = (
                            "KST Analysis inputs (units: mm)\n\n"
                            + "\n".join(summary_lines)
                            + "\n\nProceed with analysis?"
                        )

                        try:
                            confirm = ui.messageBox(
                                summary_text,
                                "Confirm Constraints",
                                adsk.core.MessageBoxButtonTypes.OKCancelButtonType,
                            )
                            if hasattr(adsk.core, "MessageBoxResult") and confirm != adsk.core.MessageBoxResult.OK:
                                _step("run_analysis_in_dialog_preconfirm", "SKIP", reason="User cancelled")
                                return
                        except Exception:
                            # If OK/Cancel isn't available, show OK-only summary.
                            ui.messageBox(summary_text, "Confirm Constraints")

                        existing_proc = state.get("subprocess")
                        if state.get("analysis_running") or (
                            existing_proc is not None and existing_proc.poll() is None
                        ):
                            ui.messageBox("An analysis is already running. Please wait for it to complete.")
                            return

                        in_path = _write_input_json()
                        out_path = _run_external_analysis(in_path)
                        cmd_inputs.itemById("kst_results").text = "Running analysis..."

                    elif changed.id == "kst_remove_last" and getattr(remove_last_action, "value", False):
                        remove_last_action.value = False
                        if state["constraints"]:
                            _step("ui_remove_last_constraint", "START", constraints_total=len(state["constraints"]))
                            state["constraints"].pop()
                            _update_constraints_box()
                            try:
                                import visualizer
                                visualizer.draw_constraint_markers(app, state["constraints"])
                                visualizer.clear_kst_weakest_constraint_arrows(app)
                            except Exception:
                                pass
                            cur_type = type_in.selectedItem.name if type_in.selectedItem else "Point"
                            name_in.value = _next_cp_name(cur_type)
                            _step("ui_remove_last_constraint", "SUCCESS", constraints_total=len(state["constraints"]))
                            _update_pick_feedback()

                    elif changed.id == "kst_optimize_selected" and getattr(optimize_selected_action, "value", False):
                        optimize_selected_action.value = False
                        if not state["constraints"]:
                            ui.messageBox("Add at least one constraint before optimizing.")
                            return
                        try:
                            in_path = _write_input_json()
                            _step("ui_optimize_selected", "WRITE_OK", in_path=in_path)
                        except Exception as e:
                            ui.messageBox(f"Failed to save constraints for optimization: {e}")
                            _step("ui_optimize_selected", "FAIL_WRITE", error=str(e))
                            return

                        # Determine which constraint is selected via Edit Index.
                        try:
                            edit_idx = int((edit_index_in.value or "1").strip()) - 1
                        except Exception:
                            edit_idx = 0
                        if edit_idx < 0 or edit_idx >= len(state["constraints"]):
                            edit_idx = 0

                        # Build the same label string the Optimization Wizard uses.
                        target_label = None
                        try:
                            c = state["constraints"][edit_idx]
                            ctype = (c.get("type") or "Point").strip()
                            loc_str = c.get("location") or "0,0,0"
                            loc_parts = [x.strip() for x in loc_str.replace(",", " ").split()[:3]]
                            loc = [float(x) for x in loc_parts]
                            # Count same-type constraints before edit_idx for 1-based typed index.
                            type_count = sum(
                                1 for i in range(edit_idx)
                                if (state["constraints"][i].get("type") or "Point").strip() == ctype
                            )
                            typed_idx = type_count + 1
                            if ctype == "Point":
                                target_label = f"P{typed_idx} Point  loc=({loc[0]:.1f}, {loc[1]:.1f}, {loc[2]:.1f})"
                            elif ctype == "Pin":
                                target_label = f"PIN{typed_idx}  loc=({loc[0]:.1f}, {loc[1]:.1f}, {loc[2]:.1f})"
                            elif ctype == "Line":
                                target_label = f"LINE{typed_idx}  loc=({loc[0]:.1f}, {loc[1]:.1f}, {loc[2]:.1f})"
                            elif ctype == "Plane":
                                target_label = f"PLANE{typed_idx}  loc=({loc[0]:.1f}, {loc[1]:.1f}, {loc[2]:.1f})"
                        except Exception as exc:
                            logger.exception("Failed to build target label: %s", exc)

                        # Close this command, then open the Optimization Wizard.
                        try:
                            optim_def = ui.commandDefinitions.itemById("KstAnalysis_OptimWizard")
                            if optim_def is None:
                                ui.messageBox(
                                    "Optimization Wizard is not registered. "
                                    "Restart Fusion 360 with the latest add-in build."
                                )
                                return
                        except Exception as e:
                            ui.messageBox(f"Lookup of Optimization Wizard failed: {e}")
                            return

                        # Skip the results popup when transitioning to optimization.
                        state["skip_results_popup"] = True

                        # Schedule the optimization launch after this dialog closes.
                        try:
                            cmd.doExecute(False)
                        except Exception:
                            pass
                        try:
                            if target_label:
                                try:
                                    from .optimization_command import open_optimization_with_target
                                    open_optimization_with_target(target_label)
                                except Exception:
                                    # Fallback if import fails (e.g. circular import).
                                    optim_def.execute()
                            else:
                                optim_def.execute()
                            _step("ui_optimize_selected", "LAUNCHED", target_label=target_label)
                        except Exception as e:
                            ui.messageBox(f"Failed to open Optimization Wizard: {e}")
                            _step("ui_optimize_selected", "FAIL_LAUNCH", error=str(e))
                        return

                    elif changed.id == "kst_motion_threshold":
                        # Redraw the all-motion arrows with the new threshold,
                        # without re-running the engine. Only fires after a
                        # successful analysis (when last_motion_data is set).
                        cached = state.get("last_motion_data")
                        if cached:
                            try:
                                import visualizer

                                thr = float(motion_threshold_in.valueOne)
                                visualizer.clear_kst_motion_arrows(app)
                                visualizer.draw_all_motions(app, cached, threshold=thr)
                            except Exception:
                                pass
                        return

                    elif changed.id == "kst_clear_viz" and getattr(clear_viz_action, "value", False):
                        clear_viz_action.value = False
                        try:
                            import visualizer
                            visualizer.clear_kst_graphics(app)
                            # Re-render the constraint markers so the user
                            # still sees their picks.
                            if state["constraints"]:
                                visualizer.draw_constraint_markers(app, state["constraints"])
                        except Exception:
                            pass
                        _step("ui_clear_visualization", "SUCCESS")
                        return

                    elif changed.id == "kst_clear_all" and getattr(clear_all_action, "value", False):
                        clear_all_action.value = False
                        _step("ui_clear_all_constraints", "START", constraints_total=len(state["constraints"]))
                        state["constraints"].clear()
                        _update_constraints_box()
                        try:
                            import visualizer
                            visualizer.clear_kst_graphics(app)
                        except Exception:
                            pass
                        cur_type = type_in.selectedItem.name if type_in.selectedItem else "Point"
                        name_in.value = _next_cp_name(cur_type)
                        _step("ui_clear_all_constraints", "SUCCESS")
                        _update_pick_feedback()

                    elif changed.id == "kst_display_unit":
                        sel = display_unit_in.selectedItem
                        if sel:
                            state["display_unit"] = sel.name
                            _update_constraints_box()
                            _update_pick_feedback()
                except Exception as e:
                    try:
                        _step("ui_input_changed", "FAIL", error=str(e))
                        ui.messageBox(f"KST input change error: {e}")
                    except Exception:
                        pass

        class _ExecuteHandler(adsk.core.CommandEventHandler):
            def __init__(self):
                super().__init__()

            def notify(self, event_args):
                try:
                    # OK closes the dialog. If results exist, show them as a final popup;
                    # otherwise just exit (users can run in-dialog via "Run Analysis").
                    # Skip the popup when transitioning to the Optimization Wizard.
                    if state.get("skip_results_popup"):
                        return
                    try:
                        out_path = os.path.join(state["output_dir"], "results_wizard.txt")
                        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                            with open(out_path, "r", encoding="utf-8") as f:
                                lines = f.read().strip().splitlines()
                            if len(lines) >= 2:
                                parts = lines[1].split("\t")
                                if len(parts) >= 4:
                                    ui.messageBox(
                                        f"WTR={parts[0]}\nMRR={parts[1]}\nMTR={parts[2]}\nTOR={parts[3]}\n\n{out_path}",
                                        "KST Analysis Results",
                                    )
                    except Exception:
                        pass
                except Exception as e:
                    _step("execute_close", "FAIL", error=str(e))
                    ui.messageBox(f"KST analysis failed: {e}")

        class _DestroyHandler(adsk.core.CommandEventHandler):
            def __init__(self):
                super().__init__()

            def notify(self, event_args):
                try:
                    app.unregisterCustomEvent(state.get("completion_event_id", ""))
                except Exception:
                    pass
                try:
                    proc = state.get("subprocess")
                    if proc is not None and proc.poll() is None:
                        proc.kill()
                        _step("destroy", "KILL_SUBPROCESS", pid=proc.pid)
                    state["analysis_running"] = False
                except Exception:
                    pass

        input_changed_handler = _InputChangedHandler()
        exec_handler = _ExecuteHandler()
        destroy_handler = _DestroyHandler()

        cmd.inputChanged.add(input_changed_handler)
        cmd.execute.add(exec_handler)
        cmd.destroy.add(destroy_handler)

        cls._handlers.extend([input_changed_handler, exec_handler, destroy_handler])

    @classmethod
    def _on_execute(cls, args):
        # Execute is handled by the native-command UI's execute handler.
        return
