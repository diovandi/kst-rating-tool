"""
Fusion 360 command: KST Optimization Wizard.

Native Fusion command palette workflow for constraint optimization. Modes:
- Revision: sweep one constraint over a Line search space.
- Group Revision: move one or more constraint groups through shared line searches.
- Discrete candidates: enter explicit candidate positions per constraint.
- Reduction: try removing N constraints, see how the rating changes.

Workflow:
1. Auto-load ~/Documents/KstAnalysis/wizard_input.json (the most recent
   analysis input; Analysis Wizard writes it).
2. Pick target constraint from dropdown.
3. Pick mode and parameters.
4. Click Generate to write wizard_optimization.json.
5. Click Run to spawn `scripts/run_wizard_optimization.py` as a subprocess.
   Progress polls the .progress sidecar; results display in the dialog.
6. The optimal (best-WTR) candidate's constraint position is overlaid on
   the model in green; the baseline is shown in dim red.
"""

import adsk.core
import adsk.fusion
from datetime import datetime
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid


_ADDIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ADDIN_DIR not in sys.path:
    sys.path.insert(0, _ADDIN_DIR)
if not os.path.exists(os.path.join(_ADDIN_DIR, "kst_rating_tool")):
    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_ADDIN_DIR)))
    _src = os.path.join(_REPO_ROOT, "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)


def _output_dir():
    if sys.platform == "win32":
        docs = os.path.join(os.environ.get("USERPROFILE", ""), "Documents")
    else:
        docs = os.path.expanduser("~/Documents")
    return os.path.join(docs, "KstAnalysis")


def _resolve_script(script_name):
    """Find a bundled or repo-local script under several plausible roots."""
    candidates = [
        # Bundle-local scripts (standalone install)
        os.path.join(_ADDIN_DIR, "scripts", script_name),
        # Repo-relative paths (development mode)
        os.path.join(
            os.path.abspath(os.path.join(_ADDIN_DIR, os.pardir, os.pardir)),
            "scripts",
            script_name,
        ),
        os.path.join(
            os.path.abspath(os.path.join(_ADDIN_DIR, os.pardir)),
            "scripts",
            script_name,
        ),
        os.path.join(
            os.path.abspath(
                os.path.join(_ADDIN_DIR, os.pardir, os.pardir, os.pardir)
            ),
            "scripts",
            script_name,
        ),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


def _resolve_runner_script():
    """Find scripts/run_wizard_optimization.py under several plausible roots."""
    return _resolve_script("run_wizard_optimization.py")


def _resolve_revision_runner_script():
    """Find scripts/run_wizard_revision.py under several plausible roots."""
    return _resolve_script("run_wizard_revision.py")


def _resolve_plot_runner_script():
    """Find scripts/plot_wizard_revision.py under several plausible roots."""
    return _resolve_script("plot_wizard_revision.py")


def _load_analysis_input(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _constraint_entries(analysis_input):
    """Return normalized constraint entries from wizard_input.json."""
    if not analysis_input:
        return []
    out = []
    for i, row in enumerate(analysis_input.get("point_contacts") or [], start=1):
        if len(row) >= 6:
            out.append({
                "label": f"P{i} Point  loc=({row[0]:.1f}, {row[1]:.1f}, {row[2]:.1f})",
                "short_label": f"P{i}",
                "type": "point",
                "index": i,
                "location": [float(row[0]), float(row[1]), float(row[2])],
            })
    for i, row in enumerate(analysis_input.get("pins") or [], start=1):
        if len(row) >= 6:
            out.append({
                "label": f"PIN{i}  loc=({row[0]:.1f}, {row[1]:.1f}, {row[2]:.1f})",
                "short_label": f"PIN{i}",
                "type": "pin",
                "index": i,
                "location": [float(row[0]), float(row[1]), float(row[2])],
            })
    for i, row in enumerate(analysis_input.get("lines") or [], start=1):
        if len(row) >= 10:
            out.append({
                "label": f"LINE{i}  loc=({row[0]:.1f}, {row[1]:.1f}, {row[2]:.1f})",
                "short_label": f"LINE{i}",
                "type": "line",
                "index": i,
                "location": [float(row[0]), float(row[1]), float(row[2])],
            })
    for i, row in enumerate(analysis_input.get("planes") or [], start=1):
        if len(row) >= 7:
            out.append({
                "label": f"PLANE{i}  loc=({row[0]:.1f}, {row[1]:.1f}, {row[2]:.1f})",
                "short_label": f"PLANE{i}",
                "type": "plane",
                "index": i,
                "location": [float(row[0]), float(row[1]), float(row[2])],
            })
    return out


def _enumerate_constraint_targets(analysis_input):
    """Return [(label, ctype, idx)] for the constraint dropdown.

    label  : human-readable string for the dropdown (e.g. "P1 Point  loc=...").
    ctype  : "point" / "pin" / "line" / "plane".
    idx    : 1-based per-type index.
    """
    return [
        (entry["label"], entry["type"], entry["index"])
        for entry in _constraint_entries(analysis_input)
    ]


def _detect_coordinate_groups(analysis_input, decimals=3):
    """Find constraints sharing the same rounded location key."""
    buckets = {}
    for entry in _constraint_entries(analysis_input):
        loc = entry["location"]
        key = tuple(round(float(v), decimals) for v in loc)
        buckets.setdefault(key, []).append(entry)

    groups = []
    for key in sorted(buckets):
        entries = buckets[key]
        if len(entries) < 2:
            continue
        members = [
            {
                "type": entry["type"],
                "index": int(entry["index"]),
                "label": entry["label"],
                "short_label": entry["short_label"],
            }
            for entry in entries
        ]
        origin = list(entries[0]["location"])
        member_text = ", ".join(member["short_label"] for member in members)
        groups.append({
            "id": f"auto_group_{len(groups) + 1}",
            "name": f"Auto Group {len(groups) + 1}",
            "origin": origin,
            "rounded_key": key,
            "members": members,
            "member_text": member_text,
            "dropdown_label": (
                f"GROUP{len(groups) + 1}  loc=({origin[0]:.1f}, {origin[1]:.1f}, {origin[2]:.1f})  "
                f"members={member_text}"
            ),
        })
    return groups


def _norm3(v):
    L = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5
    if L < 1e-12:
        return [0.0, 0.0, 1.0]
    return [v[0] / L, v[1] / L, v[2] / L]


def _parse_xyz(text, default=None):
    default = default or [0.0, 0.0, 0.0]
    try:
        vals = [float(x.strip()) for x in str(text).replace(",", " ").split()[:3]]
        if len(vals) == 3:
            return vals
    except Exception:
        pass
    return list(default)


def _build_revision_line_plan(analysis_input, ctype, idx, origin, direction, half_len, steps):
    """Build a candidate_matrix entry sweeping along a line through `origin`."""
    base_row = _baseline_row(analysis_input, ctype, idx)
    direction = _norm3(direction)
    candidates = []
    for k in range(steps + 1):
        # Step from -half_len ... +half_len about the origin.
        if steps > 0:
            t = -1.0 + 2.0 * (k / steps)
        else:
            t = 0.0
        offset = half_len * t
        pos = [
            origin[0] + offset * direction[0],
            origin[1] + offset * direction[1],
            origin[2] + offset * direction[2],
        ]
        if ctype in ("point", "pin"):
            candidates.append(pos + list(base_row[3:6]))
        elif ctype == "line":
            candidates.append(pos + list(base_row[3:10]))
        else:
            candidates.append(pos + list(base_row[3:]))
    global_idx = _global_idx(analysis_input, ctype, idx)
    return [
        {"type": ctype, "index": idx, "constraint_index": global_idx, "candidates": candidates}
    ]


def _build_discrete_plan(analysis_input, ctype, idx, positions_text):
    """Each line of positions_text is one xyz triple. Reuse baseline orientation."""
    base_row = _baseline_row(analysis_input, ctype, idx)
    positions = []
    for line in (positions_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        pos = _parse_xyz(line, default=None)
        if pos is None:
            continue
        positions.append(pos)
    if not positions:
        return []
    candidates = []
    for pos in positions:
        if ctype in ("point", "pin"):
            candidates.append(pos + list(base_row[3:6]))
        elif ctype == "line":
            candidates.append(pos + list(base_row[3:10]))
        else:
            candidates.append(pos + list(base_row[3:]))
    global_idx = _global_idx(analysis_input, ctype, idx)
    return [
        {"type": ctype, "index": idx, "constraint_index": global_idx, "candidates": candidates}
    ]


def _baseline_row(analysis_input, ctype, idx):
    """Return the baseline row for a constraint (by typed index, 1-based)."""
    key_map = {"point": "point_contacts", "pin": "pins", "line": "lines", "plane": "planes"}
    arr = analysis_input.get(key_map[ctype], []) or []
    if 1 <= idx <= len(arr):
        return list(arr[idx - 1])
    if ctype == "line":
        return [0, 0, 0, 1, 0, 0, 0, 0, 1, 1]
    if ctype == "plane":
        # Rectangular plane fallback: 15 values [px,py,pz,nx,ny,nz,type,ux,uy,uz,xlen,vx,vy,vz,ylen]
        return [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 10, 0, 1, 0, 10]
    return [0, 0, 0, 0, 0, 1]


def _member_label(member):
    prefix = {
        "point": "P",
        "pin": "PIN",
        "line": "LINE",
        "plane": "PLANE",
    }.get(member.get("type"), "CP")
    return f"{prefix}{member.get('index')}"


def _member_orientation(row):
    if len(row) >= 6:
        return row[3:6]
    return [0, 0, 1]


def _global_idx(analysis_input, ctype, idx):
    counts = {
        "point": len(analysis_input.get("point_contacts", []) or []),
        "pin": len(analysis_input.get("pins", []) or []),
        "line": len(analysis_input.get("lines", []) or []),
        "plane": len(analysis_input.get("planes", []) or []),
    }
    if ctype == "point":
        return idx
    if ctype == "pin":
        return counts["point"] + idx
    if ctype == "line":
        return counts["point"] + counts["pin"] + idx
    return counts["point"] + counts["pin"] + counts["line"] + idx


def _group_opt_markers(analysis_input, groups, x_vals):
    """Return [(baseline_loc, opt_loc, orient), ...] for grouped line-search overlay."""
    markers = []
    for group_idx, group in enumerate(groups or []):
        members = group.get("members") or []
        if not members:
            continue
        search_space = group.get("search_space") or {}
        origin = search_space.get("origin", [0, 0, 0])
        direction = _norm3(search_space.get("direction", [0, 0, 1]))
        half_length = float(search_space.get("half_length", 1.0))
        x_val = float(x_vals[group_idx]) if group_idx < len(x_vals) else 0.0

        anchor = members[0]
        anchor_row = _baseline_row(analysis_input, anchor.get("type"), int(anchor.get("index", 1)))
        anchor_loc = anchor_row[0:3]
        delta = [
            float(origin[0]) - float(anchor_loc[0]) + x_val * half_length * direction[0],
            float(origin[1]) - float(anchor_loc[1]) + x_val * half_length * direction[1],
            float(origin[2]) - float(anchor_loc[2]) + x_val * half_length * direction[2],
        ]

        for member in members:
            ctype = member.get("type")
            idx = int(member.get("index", 1))
            row = _baseline_row(analysis_input, ctype, idx)
            base_loc = row[0:3]
            opt_loc = [
                float(base_loc[0]) + delta[0],
                float(base_loc[1]) + delta[1],
                float(base_loc[2]) + delta[2],
            ]
            markers.append((base_loc, opt_loc, _member_orientation(row)))
    return markers


def _expected_group_eval_total(groups, method, de_max_eval=50):
    if str(method or "").lower() == "de":
        return max(1, int(de_max_eval or 1))
    total = 1
    for group in groups or []:
        search_space = group.get("search_space") or {}
        steps = int(search_space.get("steps", group.get("steps", 10)))
        total *= max(1, steps + 1)
    return total


def _build_reduction_plan(analysis_input, n_to_remove):
    """Reduction by replacing each candidate's constraint with a degenerate one.

    The wizard runner doesn't have a native reduction mode, so we emulate it
    by generating C(N, n_to_remove) candidate matrices in which the targeted
    constraints are deactivated. For a v1 we instead sweep the FIRST removed
    constraint over a degenerate position to approximate the effect — full
    reduction is left to a follow-up.
    """
    # Reduction is most cleanly handled by writing a discrete plan that
    # nullifies the constraint orientation. For now, signal "use the CLI
    # reduction.py" via a sentinel in the JSON. The runner ignores it but the
    # add-in detects it for a friendlier error message.
    return [{"_reduction": True, "n_to_remove": n_to_remove}]


def _looks_like_python(exec_path):
    name = os.path.basename(str(exec_path)).lower()
    return (
        name.startswith("python")
        or name.endswith("python.exe")
        or "python" in name
        or name == "py.exe"
    )


def _python_candidates():
    candidates = []
    _bundled_py = os.path.join(_ADDIN_DIR, "python", "python.exe")
    if os.path.isfile(_bundled_py):
        candidates.append(_bundled_py)
    candidates.extend(["py", "python3", "python"])
    if _looks_like_python(sys.executable):
        candidates.append(sys.executable)
    return candidates


def _subprocess_creation_flags():
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _run_python_script_sync(script_path, args, log_cb, timeout=300):
    """Run a repo/bundle helper script with the Fusion-safe Python discovery chain."""
    if not os.path.isfile(script_path):
        return False, "", f"Script not found: {script_path}"

    last_error = ""
    last_stdout = ""
    last_stderr = ""
    for py_exec in _python_candidates():
        cmd = [py_exec, script_path] + [str(a) for a in args]
        log_cb(f"[python] trying: {' '.join(cmd)}")
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                creationflags=_subprocess_creation_flags(),
                timeout=timeout,
            )
            log_cb(f"[python] rc={completed.returncode}")
            if completed.returncode == 0:
                return True, completed.stdout or "", completed.stderr or ""
            last_stdout = completed.stdout or ""
            last_stderr = completed.stderr or ""
            last_error = (
                f"{py_exec} exited with code {completed.returncode}. "
                f"{(last_stderr or last_stdout)[:300]}"
            )
            log_cb(f"[python] {last_error}")
            continue
        except FileNotFoundError:
            last_error = f"{py_exec} not found"
            log_cb(f"[python] {last_error}")
            continue
        except Exception as exc:
            last_error = str(exc)
            log_cb(f"[python] {py_exec} failed: {exc}")
            continue
    return False, last_stdout, last_stderr or last_error or "No Python interpreter found."


def _spawn_runner(script_path, in_path, out_path, log_cb):
    """Spawn the runner as a subprocess; return (proc, progress_path).

    Uses the same python-discovery fallback chain as the Analysis Wizard
    because inside Fusion ``sys.executable`` is ``Fusion360.exe``.
    """
    progress_path = out_path + ".progress"
    try:
        if os.path.exists(progress_path):
            os.remove(progress_path)
    except Exception:
        pass

    if not os.path.isfile(script_path):
        msg = f"Runner script not found: {script_path}"
        log_cb(f"[runner] ERROR: {msg}")
        return _failed_proc(msg), progress_path

    cmd = None
    for py_exec in _python_candidates():
        cmd = [py_exec, script_path, str(in_path), str(out_path)]
        log_cb(f"[runner] trying: {' '.join(cmd)}")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_subprocess_creation_flags(),
                text=True,
            )
            log_cb(f"[runner] launched with {py_exec}")
            return proc, progress_path
        except FileNotFoundError:
            log_cb(f"[runner] {py_exec} not found, trying next")
            continue
        except Exception as exc:
            log_cb(f"[runner] {py_exec} failed: {exc}")
            continue

    # If we get here, no python interpreter worked.
    msg = "No Python interpreter found for optimization runner."
    log_cb(f"[runner] ERROR: {msg}")
    return _failed_proc(msg), progress_path


def _failed_proc(message):
    """Return a process-like object for launch failures."""
    class _DummyProc:
        launch_error = message
        returncode = 1
        stderr = None
        stdout = None

        @property
        def pid(self):
            return None

        def poll(self):
            return 1

    return _DummyProc()


def _read_progress(progress_path):
    """Read the progress sidecar; return a list of dicts (one per candidate)."""
    if not os.path.isfile(progress_path):
        return []
    try:
        with open(progress_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return []
    rows = []
    for line in lines:
        parts = line.strip().split("\t")
        if len(parts) < 6:
            continue
        try:
            rows.append({
                "i": int(parts[0]),
                "total": int(parts[1]),
                "WTR": float(parts[2]),
                "MRR": float(parts[3]),
                "MTR": float(parts[4]),
                "TOR": float(parts[5]),
            })
        except ValueError:
            continue
    return rows


def _read_results_tsv(out_path):
    """Read the final results TSV as list of dicts."""
    if not os.path.isfile(out_path):
        return []
    rows = []
    try:
        with open(out_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return []
    if not lines:
        return []
    header = lines[0].strip().split("\t")
    header_idx = {name: i for i, name in enumerate(header)}
    def _x_order(item):
        name, _ = item
        try:
            return int(name[1:])
        except Exception:
            return 0

    x_cols = sorted(
        [(name, i) for name, i in header_idx.items() if name.startswith("x")],
        key=_x_order,
    )
    for line_no, line in enumerate(lines[1:], start=1):
        parts = line.strip().split("\t")
        if len(parts) < 5:
            continue
        try:
            if "candidate" in header_idx:
                cand = int(float(parts[header_idx["candidate"]]))
                wtr = float(parts[header_idx["WTR"]])
                mrr = float(parts[header_idx["MRR"]])
                mtr = float(parts[header_idx["MTR"]])
                tor = float(parts[header_idx["TOR"]])
                x_vals = [float(parts[i]) for _, i in x_cols if i < len(parts)]
            else:
                cand = line_no
                wtr = float(parts[1])
                mrr = float(parts[2])
                mtr = float(parts[3])
                tor = float(parts[4])
                x_vals = [float(parts[0])] if header and header[0].startswith("x") else []
            rows.append({
                "candidate": cand,
                "WTR": wtr,
                "MRR": mrr,
                "MTR": mtr,
                "TOR": tor,
                "x": x_vals,
            })
        except ValueError:
            continue
    return rows


def _safe_filename_part(text, fallback="run"):
    allowed = []
    for ch in str(text or ""):
        if ch.isalnum() or ch in ("-", "_", "."):
            allowed.append(ch)
        elif ch.isspace():
            allowed.append("_")
    name = "".join(allowed).strip("._-")
    return name or fallback


def _default_export_folder_name(best_candidate=None, now=None):
    now = now or datetime.now()
    stamp = now.strftime("%Y-%m-%d_%H%M%S")
    if best_candidate and "WTR" in best_candidate:
        try:
            return f"{stamp}_group_revision_WTR_{float(best_candidate['WTR']):.4g}"
        except Exception:
            pass
    return f"{stamp}_group_revision"


def _optimization_config_payload(
    *,
    mode,
    target_label,
    origin,
    direction,
    half_length,
    steps,
    group_current_members,
    group_queue,
    group_method,
    de_max_eval,
    de_seed,
    accepted_auto_group_ids,
):
    return {
        "version": 1,
        "mode": mode,
        "target_label": target_label,
        "line_search": {
            "origin": origin,
            "direction": direction,
            "half_length": float(half_length),
            "steps": int(steps),
        },
        "group_revision": {
            "current_members": list(group_current_members or []),
            "queue": list(group_queue or []),
            "method": group_method,
            "de": {
                "max_eval": int(de_max_eval),
                "seed": int(de_seed),
            },
            "accepted_auto_group_ids": list(accepted_auto_group_ids or []),
        },
    }


def _format_results_summary(rows):
    if not rows:
        return "(no results yet)"
    sorted_rows = sorted(rows, key=lambda r: -r["WTR"])  # descending WTR
    lines = ["#  candidate  WTR        MTR        TOR"]
    for rank, r in enumerate(sorted_rows[:15], start=1):
        lines.append(
            f"{rank:>2}  {r['candidate']:<8d}  {r['WTR']:<9.4g}  "
            f"{r['MTR']:<9.4g}  {r['TOR']:<9.4g}"
        )
    if len(sorted_rows) > 15:
        lines.append(f"... ({len(sorted_rows) - 15} more)")
    return "\n".join(lines)


class OptimizationCommand:
    _handlers = []
    _hosted_state = None  # set during _on_command_created so handler classes can read

    @classmethod
    def register(cls, cmd_id, panel):
        app = adsk.core.Application.get()
        ui = app.userInterface
        cmd_defs = ui.commandDefinitions

        existing = cmd_defs.itemById(cmd_id)
        if existing:
            existing.deleteMe()

        cmd_def = cmd_defs.addButtonDefinition(
            cmd_id,
            "KST Optimization Wizard",
            "Sweep a constraint over a search space, find the best WTR.",
            "",
        )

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
        cmd.isExecutedWhenPreEmpted = False
        cmd.okButtonText = "Close"

        cmd_inputs = cmd.commandInputs
        output_dir = _output_dir()
        os.makedirs(output_dir, exist_ok=True)

        analysis_path = os.path.join(output_dir, "wizard_input.json")
        analysis_input = _load_analysis_input(analysis_path) or {
            "version": 2,
            "point_contacts": [],
            "pins": [],
            "lines": [],
            "planes": [],
        }
        targets = _enumerate_constraint_targets(analysis_input)
        detected_groups = _detect_coordinate_groups(analysis_input)

        runner_script = _resolve_runner_script()
        revision_runner_script = _resolve_revision_runner_script()
        plot_runner_script = _resolve_plot_runner_script()
        log_path = os.path.join(output_dir, "fusion_optim.log")
        logger = logging.getLogger("kst_fusion_optim")
        if not logger.handlers:
            logger.setLevel(logging.DEBUG)
            try:
                fh = logging.FileHandler(log_path, encoding="utf-8")
                fh.setFormatter(
                    logging.Formatter(
                        "%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S",
                    )
                )
                logger.addHandler(fh)
            except Exception:
                pass

        run_id = uuid.uuid4().hex
        progress_event_id = f"KstAnalysisOptimProgress_{run_id}"
        state = {
            "run_id": run_id,
            "progress_event_id": progress_event_id,
            "analysis_input": analysis_input,
            "analysis_path": analysis_path,
            "targets": targets,
            "output_dir": output_dir,
            "runner_script": runner_script,
            "revision_runner_script": revision_runner_script,
            "plot_runner_script": plot_runner_script,
            "logger": logger,
            "result_rows": [],
            "best_candidate": None,
            "subprocess": None,
            "progress_path": None,
            "out_path": None,
            "group_current_members": [],
            "group_queue": [],
            "detected_auto_groups": detected_groups,
            "auto_group_review_index": 0,
            "auto_group_targets": {},
            "accepted_auto_group_ids": set(),
            "origin_auto_value": None,
            "origin_manual_override": False,
            "setting_origin_programmatically": False,
            "generated_plot_dir": None,
        }
        cls._hosted_state = state

        def _log(msg):
            try:
                logger.debug("run=%s %s", run_id, msg)
            except Exception:
                pass

        def _fire_progress_event():
            try:
                app.fireCustomEvent(progress_event_id, "")
            except Exception:
                pass

        # ---------- Inputs ----------
        label_width_guard_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_label_width_guard",
            "Constraint member selector",
            "",
            1,
            True,
        )
        try:
            label_width_guard_in.isVisible = False
        except Exception:
            pass

        help_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_help",
            "How to use",
            (
                "Pick a constraint (loaded from the last Analysis Wizard run), "
                "choose a mode, set parameters, click Generate plan then "
                "Run optimization. The viewport will mark the baseline "
                "(red) and the best candidate (green) when it's done."
            ),
            4,
            True,
        )

        # Show baseline assembly summary so the user can see what's loaded.
        cmd_inputs.addTextBoxCommandInput(
            "kst_optim_baseline",
            "Loaded baseline",
            _format_baseline_summary(analysis_input, analysis_path, targets),
            4,
            True,
        )

        target_in = cmd_inputs.addDropDownCommandInput(
            "kst_optim_target",
            "Constraint to optimize",
            adsk.core.DropDownStyles.TextListDropDownStyle,
        )
        if not targets:
            target_in.listItems.add("(no constraints — run Analysis Wizard first)", True)
        else:
            for i, (label, _, _) in enumerate(targets):
                target_in.listItems.add(label, i == 0)

        auto_group_review_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_auto_group_review",
            "Detected coordinate groups",
            "",
            4,
            True,
        )
        auto_group_accept_action = cmd_inputs.addBoolValueInput(
            "kst_optim_auto_group_accept", "Accept group", False, "", False
        )
        auto_group_skip_action = cmd_inputs.addBoolValueInput(
            "kst_optim_auto_group_skip", "Skip group", False, "", False
        )
        auto_group_accept_all_action = cmd_inputs.addBoolValueInput(
            "kst_optim_auto_group_accept_all", "Accept all groups", False, "", False
        )

        mode_in = cmd_inputs.addDropDownCommandInput(
            "kst_optim_mode",
            "Mode",
            adsk.core.DropDownStyles.TextListDropDownStyle,
        )
        for name in ("Revision (Line search)", "Group Revision", "Discrete candidates", "Reduction"):
            mode_in.listItems.add(name, name.startswith("Revision"))

        # Revision-Line params
        rev_origin_in = cmd_inputs.addStringValueInput(
            "kst_optim_rev_origin",
            "Origin (mm)  x, y, z",
            "0, 0, 0",
        )
        rev_dir_in = cmd_inputs.addStringValueInput(
            "kst_optim_rev_dir",
            "Direction  x, y, z",
            "0, 0, 1",
        )
        rev_halflen_in = cmd_inputs.addFloatSpinnerCommandInput(
            "kst_optim_rev_halflen",
            "Half-length (mm)",
            "",
            0.0,
            10000.0,
            1.0,
            10.0,
        )
        rev_steps_in = cmd_inputs.addIntegerSpinnerCommandInput(
            "kst_optim_rev_steps",
            "CIS grid intervals",
            1,
            100,
            1,
            5,
        )

        pick_line_enable_in = cmd_inputs.addBoolValueInput(
            "kst_optim_pick_line_enable",
            "Use sketch line picker",
            True,
            "",
            False,
        )
        pick_line_sel = cmd_inputs.addSelectionInput(
            "kst_optim_pick_line",
            "Sketch line (optional)",
            "Select a sketch line to auto-fill origin, direction, and half-length.",
        )
        pick_line_sel.addSelectionFilter("SketchLines")
        pick_line_sel.setSelectionLimits(0, 1)

        # Group Revision params. Fusion command inputs do not provide a
        # reliable multi-select list, so members are added one at a time from
        # the existing target dropdown.
        group_help_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_group_help",
            "Group",
            (
                "For Group Revision: choose a constraint in the dropdown above, click "
                "Add member, repeat for all members that should move together, "
                "then queue the group. To search between two endpoints, use their "
                "midpoint as origin and half their distance as half-length."
            ),
            4,
            True,
        )
        group_add_member_action = cmd_inputs.addBoolValueInput(
            "kst_optim_group_add_member", "Add member", False, "", False
        )
        group_remove_member_action = cmd_inputs.addBoolValueInput(
            "kst_optim_group_remove_member", "Remove last member", False, "", False
        )
        group_clear_members_action = cmd_inputs.addBoolValueInput(
            "kst_optim_group_clear_members", "Clear members", False, "", False
        )
        group_members_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_group_members", "Current group", "(empty)", 3, True
        )
        group_add_action = cmd_inputs.addBoolValueInput(
            "kst_optim_group_add", "Queue group", False, "", False
        )
        group_remove_action = cmd_inputs.addBoolValueInput(
            "kst_optim_group_remove", "Remove group", False, "", False
        )
        group_clear_action = cmd_inputs.addBoolValueInput(
            "kst_optim_group_clear", "Clear queue", False, "", False
        )
        group_queue_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_group_queue", "Groups queue", "(none)", 5, True
        )
        group_method_in = cmd_inputs.addDropDownCommandInput(
            "kst_optim_group_method",
            "Search method",
            adsk.core.DropDownStyles.TextListDropDownStyle,
        )
        group_method_in.listItems.add("CIS", True)
        group_method_in.listItems.add("DE", False)
        group_de_max_eval_in = cmd_inputs.addIntegerSpinnerCommandInput(
            "kst_optim_group_de_max_eval",
            "DE max evals",
            1,
            10000,
            1,
            50,
        )
        group_de_seed_in = cmd_inputs.addIntegerSpinnerCommandInput(
            "kst_optim_group_de_seed",
            "DE seed",
            0,
            2147483647,
            1,
            42,
        )
        expected_eval_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_expected_evals",
            "Expected evals",
            "(queue a group first)",
            2,
            True,
        )

        # Discrete params
        disc_text_in = cmd_inputs.addStringValueInput(
            "kst_optim_disc_text",
            "Candidate positions  (one x, y, z per line)",
            "",
        )

        # Reduction params
        red_n_in = cmd_inputs.addIntegerSpinnerCommandInput(
            "kst_optim_red_n",
            "Number to remove (N)",
            1,
            5,
            1,
            1,
        )

        gen_action = cmd_inputs.addBoolValueInput(
            "kst_optim_gen", "Generate plan", False, "", False
        )
        run_action = cmd_inputs.addBoolValueInput(
            "kst_optim_run", "Run optimization", False, "", False
        )
        cancel_action = cmd_inputs.addBoolValueInput(
            "kst_optim_cancel", "Cancel running", False, "", False
        )
        load_action = cmd_inputs.addBoolValueInput(
            "kst_optim_load", "Load results", False, "", False
        )
        plot_action = cmd_inputs.addBoolValueInput(
            "kst_optim_plot", "Generate plots", False, "", False
        )
        export_action = cmd_inputs.addBoolValueInput(
            "kst_optim_export", "Export run", False, "", False
        )
        save_cfg_action = cmd_inputs.addBoolValueInput(
            "kst_optim_save_cfg", "Save config", False, "", False
        )
        load_cfg_action = cmd_inputs.addBoolValueInput(
            "kst_optim_load_cfg", "Load config", False, "", False
        )

        status_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_status", "Status", "(idle)", 2, True
        )
        progress_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_progress", "Progress", "", 2, True
        )
        results_in = cmd_inputs.addTextBoxCommandInput(
            "kst_optim_results", "Top results (sorted by WTR desc)", "(none yet)", 8, True
        )

        # ---------- Visibility helpers ----------
        def _iter_list_items(dropdown):
            try:
                items = dropdown.listItems
                raw_count = items.count() if callable(items.count) else items.count
                count = int(raw_count)
                for i in range(count):
                    item = items.item(i)
                    if item:
                        yield item
                return
            except Exception:
                pass
            try:
                for item in dropdown.listItems:
                    if item:
                        yield item
            except Exception:
                return

        def _dropdown_selected_name(dropdown, default=""):
            try:
                for item in _iter_list_items(dropdown):
                    try:
                        if item.isSelected:
                            return item.name
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                item = dropdown.selectedItem
                if item:
                    return item.name
            except Exception:
                pass
            return default

        def _select_dropdown_item(dropdown, label):
            matched = False
            for item in _iter_list_items(dropdown):
                try:
                    is_match = item.name == label
                    item.isSelected = is_match
                    matched = matched or is_match
                except Exception:
                    pass
            return matched

        def _select_mode(label):
            if _select_dropdown_item(mode_in, label):
                _refresh_mode_visibility()

        def _selected_auto_group():
            label = _dropdown_selected_name(target_in)
            return (state.get("auto_group_targets") or {}).get(label)

        def _current_review_group():
            groups = state.get("detected_auto_groups") or []
            accepted = state.get("accepted_auto_group_ids") or set()
            idx = int(state.get("auto_group_review_index", 0))
            while idx < len(groups) and groups[idx].get("id") in accepted:
                idx += 1
            state["auto_group_review_index"] = idx
            if idx < len(groups):
                return groups[idx], idx, len(groups)
            return None, idx, len(groups)

        def _refresh_auto_group_review():
            group, idx, total = _current_review_group()
            visible = group is not None
            for w in (
                auto_group_review_in,
                auto_group_accept_action,
                auto_group_skip_action,
                auto_group_accept_all_action,
            ):
                try:
                    w.isVisible = visible
                except Exception:
                    pass
                try:
                    w.isEnabled = visible
                except Exception:
                    pass
            if not visible:
                auto_group_review_in.text = ""
                return
            origin = group.get("origin", [0, 0, 0])
            auto_group_review_in.text = (
                f"Group {idx + 1} of {total}: {group.get('member_text', '')}\n"
                f"Shared location: ({origin[0]:.3f}, {origin[1]:.3f}, {origin[2]:.3f}) mm\n"
                "Accept to make this group selectable in the constraint dropdown."
            )

        def _add_auto_group_target(group):
            label = group.get("dropdown_label")
            if not label:
                return False
            targets_map = state.setdefault("auto_group_targets", {})
            if label in targets_map:
                return False
            targets_map[label] = group
            state.setdefault("accepted_auto_group_ids", set()).add(group.get("id"))
            try:
                target_in.listItems.add(label, False)
            except Exception:
                pass
            return True

        def _accept_current_auto_group():
            group, idx, _ = _current_review_group()
            if group is None:
                return False
            added = _add_auto_group_target(group)
            state["auto_group_review_index"] = idx + 1
            _refresh_auto_group_review()
            status_in.text = (
                f"Accepted {group.get('name', 'group')}." if added
                else "Group was already accepted."
            )
            return True

        def _accept_all_auto_groups():
            added = 0
            for group in state.get("detected_auto_groups") or []:
                if _add_auto_group_target(group):
                    added += 1
            state["auto_group_review_index"] = len(state.get("detected_auto_groups") or [])
            _refresh_auto_group_review()
            status_in.text = f"Accepted {added} detected group(s)."

        def _skip_current_auto_group():
            group, idx, _ = _current_review_group()
            if group is None:
                return
            state["auto_group_review_index"] = idx + 1
            _refresh_auto_group_review()
            status_in.text = f"Skipped {group.get('name', 'group')}."

        def _invalidate_plan():
            state["plan_path"] = None

        def _refresh_expected_text():
            groups = state.get("group_queue") or []
            method = _dropdown_selected_name(group_method_in, "CIS")
            de_max_eval = int(group_de_max_eval_in.value)
            if not groups:
                expected_eval_in.text = "(queue a group first)"
                return
            expected_total = _expected_group_eval_total(groups, method, de_max_eval)
            if method.upper() == "DE":
                expected_eval_in.text = (
                    f"DE configured max: {expected_total}. It may stop after fewer real evals."
                )
            else:
                factors = []
                for group in groups:
                    ss = group.get("search_space") or {}
                    factors.append(str(int(ss.get("steps", 10)) + 1))
                expected_eval_in.text = (
                    f"{' x '.join(factors)} = {expected_total}. "
                    "Intervals=5 means 6 samples across the full span."
                )

        def _refresh_mode_visibility():
            sel = _dropdown_selected_name(mode_in)
            is_group = sel.startswith("Group Revision")
            is_rev = sel.startswith("Revision")
            is_disc = sel.startswith("Discrete")
            is_red = sel.startswith("Reduction")
            line_inputs_visible = is_rev or is_group
            try:
                target_in.name = "Member selector" if is_group else "Constraint"
            except Exception:
                pass
            try:
                if is_group:
                    help_in.text = (
                        "Pick members, queue one or more groups, then run. "
                        "Use CIS for 1-2 groups; use DE for higher-dimensional cases."
                    )
                else:
                    help_in.text = (
                        "Pick a constraint (loaded from the last Analysis Wizard run), "
                        "choose a mode, set parameters, click Generate plan then "
                        "Run optimization. The viewport will mark the baseline "
                        "(red) and the best candidate (green) when it's done."
                    )
            except Exception:
                pass
            for w in (rev_origin_in, rev_dir_in, rev_halflen_in, rev_steps_in):
                try:
                    w.isVisible = line_inputs_visible
                except Exception:
                    pass
            # Keep the sketch-line SelectionCommandInput disabled for now.
            # In Fusion palettes it can keep viewport selection focus after the
            # checkbox is cleared, which blocks normal part/feature clicks.
            for w in (pick_line_enable_in, pick_line_sel):
                try:
                    w.isVisible = False
                except Exception:
                    pass
                try:
                    w.isEnabled = False
                except Exception:
                    pass
            try:
                pick_line_enable_in.value = False
            except Exception:
                pass
            for w in (
                group_help_in,
                group_add_member_action,
                group_remove_member_action,
                group_clear_members_action,
                group_members_in,
                group_add_action,
                group_remove_action,
                group_clear_action,
                group_queue_in,
                group_method_in,
                group_de_max_eval_in,
                group_de_seed_in,
                expected_eval_in,
            ):
                try:
                    w.isVisible = is_group
                except Exception:
                    pass
                try:
                    w.isEnabled = is_group
                except Exception:
                    pass
            try:
                disc_text_in.isVisible = is_disc
            except Exception:
                pass
            try:
                red_n_in.isVisible = is_red
            except Exception:
                pass
            try:
                if is_group:
                    method = _dropdown_selected_name(group_method_in, "CIS")
                    is_de = method.upper() == "DE"
                    group_de_max_eval_in.isVisible = is_de
                    group_de_seed_in.isVisible = is_de
            except Exception:
                pass
            try:
                _refresh_expected_text()
            except Exception:
                pass

        _refresh_mode_visibility()
        _refresh_auto_group_review()

        def _format_xyz(vals):
            return "{:.4g}, {:.4g}, {:.4g}".format(
                float(vals[0]), float(vals[1]), float(vals[2])
            )

        def _set_origin_to_target_baseline(force=False, update_direction=True):
            selected_group = _selected_auto_group()
            if selected_group:
                next_origin = _format_xyz(selected_group.get("origin", [0, 0, 0]))
                current_origin = str(getattr(rev_origin_in, "value", "")).strip()
                previous_auto = state.get("origin_auto_value")
                is_still_auto = (
                    not state.get("origin_manual_override")
                    or not current_origin
                    or current_origin == previous_auto
                )
                state["origin_auto_value"] = next_origin
                if force or is_still_auto:
                    try:
                        state["setting_origin_programmatically"] = True
                        rev_origin_in.value = next_origin
                    finally:
                        state["setting_origin_programmatically"] = False
                    state["origin_manual_override"] = False
                return

            selected_label = _dropdown_selected_name(target_in)
            sel_idx = 0
            for i, (label, _, _) in enumerate(targets):
                if label == selected_label:
                    sel_idx = i
                    break
            if not targets or sel_idx >= len(targets):
                return
            _, ctype, idx = targets[sel_idx]
            base = _baseline_row(analysis_input, ctype, idx)
            next_origin = _format_xyz(base[0:3])
            current_origin = str(getattr(rev_origin_in, "value", "")).strip()
            previous_auto = state.get("origin_auto_value")
            is_still_auto = (
                not state.get("origin_manual_override")
                or not current_origin
                or current_origin == previous_auto
            )
            state["origin_auto_value"] = next_origin
            if force or is_still_auto:
                try:
                    state["setting_origin_programmatically"] = True
                    rev_origin_in.value = next_origin
                finally:
                    state["setting_origin_programmatically"] = False
                state["origin_manual_override"] = False
            if update_direction and ctype in ("point", "pin", "line", "plane") and len(base) >= 6:
                rev_dir_in.value = _format_xyz(base[3:6])

        # Pre-select target if the Analysis Wizard stashed one.
        pending = getattr(OptimizationCommand, "_pending_target_label", None)
        if pending and targets:
            for i, (label, _, _) in enumerate(targets):
                if label == pending:
                    # Deselect all, then select the matching item.
                    for li in _iter_list_items(target_in):
                        li.isSelected = False
                    target_in.listItems.item(i).isSelected = True
                    break
            # Clear so it doesn't persist on subsequent opens.
            OptimizationCommand._pending_target_label = None
            _set_origin_to_target_baseline()
        elif targets:
            _set_origin_to_target_baseline()

        # ---------- Plan generation / run / load ----------
        def _selected_target():
            if not targets:
                return None
            label = _dropdown_selected_name(target_in)
            if label in (state.get("auto_group_targets") or {}):
                return None
            for entry in targets:
                if entry[0] == label:
                    return entry
            return targets[0]

        def _load_auto_group_target(group):
            if not group:
                return False
            _select_mode("Group Revision")
            state["group_current_members"] = [
                {
                    "type": member["type"],
                    "index": int(member["index"]),
                    "label": member.get("label") or _member_label(member),
                }
                for member in group.get("members", [])
            ]
            _set_origin_to_target_baseline(update_direction=False)
            _refresh_group_texts()
            status_in.text = (
                f"Loaded {group.get('name', 'group')} into current group. "
                "Set line parameters, then Add group to queue."
            )
            return True

        def _refresh_group_texts():
            members = state.get("group_current_members") or []
            if members:
                group_members_in.text = ", ".join(_member_label(m) for m in members)
            else:
                group_members_in.text = "(empty)"
            groups = state.get("group_queue") or []
            if groups:
                lines = []
                for i, group in enumerate(groups, start=1):
                    member_text = ", ".join(_member_label(m) for m in group.get("members", []))
                    ss = group.get("search_space") or {}
                    origin = ss.get("origin", [0, 0, 0])
                    direction = ss.get("direction", [0, 0, 1])
                    half_len = ss.get("half_length", 0)
                    steps = ss.get("steps", 0)
                    lines.append(
                        f"G{i}: {member_text} | line origin={origin} "
                        f"dir={direction} half={half_len:g} steps={steps}"
                    )
                group_queue_in.text = "\n".join(lines)
            else:
                group_queue_in.text = "(none)"
            try:
                _refresh_expected_text()
            except Exception:
                pass

        def _add_selected_member_to_group():
            tgt = _selected_target()
            if tgt is None:
                return
            label, ctype, idx = tgt
            member = {"type": ctype, "index": int(idx), "label": label}
            members = state.setdefault("group_current_members", [])
            for existing in members:
                if existing.get("type") == member["type"] and int(existing.get("index", 0)) == member["index"]:
                    status_in.text = "Member already in current group."
                    return
            members.append(member)
            _refresh_group_texts()
            status_in.text = f"Added {_member_label(member)} to current group."

        def _add_current_group_to_queue():
            members = list(state.get("group_current_members") or [])
            if not members:
                ui.messageBox("Add at least one member before adding a group.")
                return False
            origin = _parse_xyz(rev_origin_in.value)
            direction = _norm3(_parse_xyz(rev_dir_in.value, default=[0, 0, 1]))
            half_len = float(rev_halflen_in.value)
            steps = int(rev_steps_in.value)
            group = {
                "name": f"Group {len(state.get('group_queue') or []) + 1}",
                "members": [{"type": m["type"], "index": int(m["index"])} for m in members],
                "search_space": {
                    "type": "line",
                    "origin": origin,
                    "direction": direction,
                    "half_length": half_len,
                    "steps": steps,
                },
            }
            state.setdefault("group_queue", []).append(group)
            state["group_current_members"] = []
            _refresh_group_texts()
            return True

        _refresh_group_texts()

        def _write_plan():
            mode = _dropdown_selected_name(mode_in)
            has_group_setup = bool(
                state.get("group_queue") or state.get("group_current_members")
            )
            tgt = _selected_target()
            if tgt is None and not (mode.startswith("Group Revision") or has_group_setup):
                return None
            ctype = idx = None
            modified_entry = {}
            if tgt is not None:
                _, ctype, idx = tgt
                modified_entry = {
                    "type": ctype,
                    "index": idx,
                }
            candidate_matrix = []
            if mode.startswith("Group Revision") or has_group_setup:
                groups = list(state.get("group_queue") or [])
                if not groups and state.get("group_current_members"):
                    if not _add_current_group_to_queue():
                        return None
                    groups = list(state.get("group_queue") or [])
                if not groups:
                    ui.messageBox("Add at least one group to the queue.")
                    return None
                method = _dropdown_selected_name(group_method_in, "CIS")
                de_max_eval = int(group_de_max_eval_in.value)
                de_seed = int(group_de_seed_in.value)
                expected_total = _expected_group_eval_total(groups, method, de_max_eval)
                payload = {
                    "version": 2,
                    "analysis_input": analysis_input,
                    "optimization": {
                        "method": method.lower(),
                        "objective": "WTR",
                        "groups": groups,
                        "de": {
                            "max_eval": de_max_eval,
                            "seed": de_seed,
                        },
                    },
                }
                in_path = os.path.join(output_dir, "wizard_revision.json")
                with open(in_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                state["plan_summary"] = {
                    "grouped": True,
                    "groups": groups,
                    "method": method.lower(),
                    "expected_total": expected_total,
                }
                expected_eval_in.text = (
                    f"Expected evaluations: {expected_total}"
                    if method.upper() == "CIS"
                    else f"DE configured max: {expected_total}"
                )
                state["plan_runner_script"] = state["revision_runner_script"]
                _log(f"group plan written groups={len(groups)} method={method} -> {in_path}")
                return in_path
            if mode.startswith("Revision"):
                if ctype is None or idx is None:
                    ui.messageBox("Select a constraint to optimize.")
                    return None
                origin = _parse_xyz(rev_origin_in.value)
                direction = _parse_xyz(rev_dir_in.value, default=[0, 0, 1])
                half_len = float(rev_halflen_in.value)
                steps = int(rev_steps_in.value)
                modified_entry["search_space"] = {"type": "line", "num_steps": steps}
                candidate_matrix = _build_revision_line_plan(
                    analysis_input, ctype, idx, origin, direction, half_len, steps
                )
            elif mode.startswith("Discrete"):
                modified_entry["search_space"] = {"type": "discrete"}
                candidate_matrix = _build_discrete_plan(
                    analysis_input, ctype, idx, disc_text_in.value
                )
            elif mode.startswith("Reduction"):
                # Reduction is not yet wired through the runner. Tell the user.
                ui.messageBox(
                    "Reduction mode is not yet supported by the Fusion-launched "
                    "runner. Use the CLI: \n\n"
                    "  python scripts/run_wizard_optimization.py "
                    "with a candidate matrix that nullifies the target.\n\n"
                    "(Use Revision/Line or Discrete from this dialog for now.)"
                )
                return None
            if not candidate_matrix:
                ui.messageBox("No candidates were generated. Check inputs.")
                return None

            payload = {
                "version": 1,
                "analysis_input": analysis_input,
                "optimization": {
                    "modified_constraints": [modified_entry],
                    "candidate_matrix": candidate_matrix,
                },
            }
            in_path = os.path.join(output_dir, "wizard_optimization.json")
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            _log(f"plan written candidates={len(candidate_matrix[0]['candidates'])} -> {in_path}")
            state["plan_summary"] = {
                "grouped": False,
                "ctype": ctype,
                "idx": idx,
                "candidates": candidate_matrix[0]["candidates"],
                "baseline": _baseline_row(analysis_input, ctype, idx),
                "expected_total": len(candidate_matrix[0]["candidates"]),
            }
            state["plan_runner_script"] = state["runner_script"]
            return in_path

        def _run():
            in_path = state.get("plan_path") or os.path.join(output_dir, "wizard_optimization.json")
            if not os.path.isfile(in_path):
                ui.messageBox("Generate the plan first.")
                return
            out_path = os.path.join(output_dir, "results_wizard_optim.txt")
            state["out_path"] = out_path
            state["last_stdout"] = ""
            state["last_stderr"] = ""
            state["result_rows"] = []
            state["best_candidate"] = None
            state["generated_plot_dir"] = None
            state["active_run_token"] = datetime.now().strftime("%Y%m%d_%H%M%S")
            stdout_path = out_path + ".stdout.txt"
            stderr_path = out_path + ".stderr.txt"
            state["stdout_path"] = stdout_path
            state["stderr_path"] = stderr_path
            for path in (out_path, out_path + ".progress", stdout_path, stderr_path):
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass

            # Best-effort: erase the previous optimization markers.
            try:
                import visualizer
                visualizer.clear_kst_motion_arrows(app)
                visualizer._clear_graphics_group(app, "KstAnalysisOptimization")
            except Exception:
                pass

            script_path = state.get("plan_runner_script") or state["runner_script"]
            proc, progress_path = _spawn_runner(script_path, in_path, out_path, _log)
            state["subprocess"] = proc
            state["progress_path"] = progress_path
            expected_total = int((state.get("plan_summary") or {}).get("expected_total") or 0)
            state["expected_total"] = expected_total
            if getattr(proc, "launch_error", ""):
                state["last_stderr"] = proc.launch_error
                status_in.text = f"Failed to launch optimizer: {proc.launch_error}"
                progress_in.text = "(not started)"
                _log(f"launch failed: {proc.launch_error}")
                return
            status_in.text = "Running..."
            if expected_total:
                progress_in.text = f"Starting baseline analysis... expected {expected_total} evals"
            else:
                progress_in.text = "Starting baseline analysis..."
            _log(f"started pid={proc.pid} expected_total={expected_total}")

            # Background thread polls progress; Fusion UI updates are requested
            # through a custom event so they run on the Fusion main thread.
            def _bg_poll():
                while proc.poll() is None:
                    _fire_progress_event()
                    time.sleep(0.5)
                # Process exited; record stderr for diagnostics.
                try:
                    out, err = proc.communicate(timeout=1)
                except Exception:
                    out = ""
                    err = ""
                state["last_stdout"] = out or ""
                state["last_stderr"] = err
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
                _log(f"finished rc={proc.returncode}  stderr_bytes={len(err or '')}")
                _fire_progress_event()

            t = threading.Thread(target=_bg_poll, daemon=True)
            t.start()

        def _refresh_progress_text():
            progress_path = state.get("progress_path")
            if not progress_path:
                progress_in.text = "(no run yet)"
                return
            proc = state.get("subprocess")
            expected_total = int(state.get("expected_total") or 0)
            rows = _read_progress(progress_path)
            out_path = state.get("out_path", "")
            proc_done = bool(proc and proc.poll() is not None)
            if not rows:
                if proc_done:
                    final_rows = _read_results_tsv(out_path)
                    if proc.returncode == 0 and final_rows:
                        actual = len(final_rows)
                        note = (
                            f" (configured max {expected_total})"
                            if expected_total and expected_total != actual else ""
                        )
                        last = final_rows[-1]
                        progress_in.text = (
                            f"{actual} / {actual} done{note}   "
                            f"latest WTR={last['WTR']:.4g}  MTR={last['MTR']:.4g}"
                        )
                        status_in.text = "Done. Click 'Load results'."
                    else:
                        err = state.get("last_stderr", "") or getattr(proc, "launch_error", "") or ""
                        progress_in.text = "(no progress written)"
                        status_in.text = f"Subprocess exited with code {proc.returncode}.\n{err[:300]}"
                else:
                    progress_in.text = (
                        f"Starting baseline analysis... expected {expected_total} evals"
                        if expected_total else
                        "Starting baseline analysis..."
                    )
                return
            last = rows[-1]
            done = len(rows)
            if proc_done and proc.returncode == 0 and os.path.isfile(out_path):
                final_rows = _read_results_tsv(out_path)
                if final_rows:
                    actual = len(final_rows)
                    done = actual
                    last_result = final_rows[-1]
                    note = (
                        f" (configured max {expected_total})"
                        if expected_total and expected_total != actual else ""
                    )
                    progress_in.text = (
                        f"{actual} / {actual} done{note}   "
                        f"latest WTR={last_result['WTR']:.4g}  MTR={last_result['MTR']:.4g}"
                    )
                    status_in.text = "Done. Click 'Load results'."
                    return
            progress_in.text = (
                f"{done} / {last['total']} done   "
                f"latest WTR={last['WTR']:.4g}  MTR={last['MTR']:.4g}"
            )

            if proc and not proc_done:
                status_in.text = f"Running… ({done}/{last['total']})"
            elif proc:
                if proc.returncode == 0:
                    status_in.text = "Done. Click 'Load results'."
                else:
                    err = state.get("last_stderr", "") or ""
                    status_in.text = f"Subprocess exited with code {proc.returncode}.\n{err[:200]}"

        def _load_results():
            out_path = state.get("out_path") or os.path.join(output_dir, "results_wizard_optim.txt")
            rows = _read_results_tsv(out_path)
            if not rows:
                results_in.text = "(no results file yet)"
                return
            state["result_rows"] = rows
            results_in.text = _format_results_summary(rows)
            best = max(rows, key=lambda r: r["WTR"])
            state["best_candidate"] = best
            _log(
                f"results loaded n={len(rows)} best=#{best['candidate']} "
                f"WTR={best['WTR']:.6g}"
            )
            _draw_optimization_overlay(best)
            _refresh_progress_text()

        def _config_path():
            return os.path.join(output_dir, "optimization_config.json")

        def _save_optimization_config():
            payload = _optimization_config_payload(
                mode=_dropdown_selected_name(mode_in),
                target_label=_dropdown_selected_name(target_in),
                origin=_parse_xyz(rev_origin_in.value),
                direction=_parse_xyz(rev_dir_in.value, default=[0, 0, 1]),
                half_length=float(rev_halflen_in.value),
                steps=int(rev_steps_in.value),
                group_current_members=state.get("group_current_members") or [],
                group_queue=state.get("group_queue") or [],
                group_method=_dropdown_selected_name(group_method_in, "CIS"),
                de_max_eval=int(group_de_max_eval_in.value),
                de_seed=int(group_de_seed_in.value),
                accepted_auto_group_ids=state.get("accepted_auto_group_ids") or set(),
            )
            try:
                dlg = ui.createFileDialog()
                dlg.title = "Save Optimization Configuration"
                dlg.filter = "JSON files (*.json)"
                dlg.initialDirectory = output_dir
                dlg.initialFilename = "optimization_config.json"
                if dlg.showSave() != adsk.core.DialogResults.DialogOK:
                    return None
                path = dlg.filename
            except Exception:
                path = _config_path()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            return path

        def _load_optimization_config():
            try:
                dlg = ui.createFileDialog()
                dlg.title = "Load Optimization Configuration"
                dlg.filter = "JSON files (*.json)"
                dlg.initialDirectory = output_dir
                if dlg.showOpen() != adsk.core.DialogResults.DialogOK:
                    return None
                path = dlg.filename
            except Exception:
                path = _config_path()
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                raise RuntimeError("Invalid optimization config format.")

            for group_id in payload.get("group_revision", {}).get("accepted_auto_group_ids", []):
                for group in state.get("detected_auto_groups") or []:
                    if group.get("id") == group_id:
                        _add_auto_group_target(group)
                        break

            target_label = payload.get("target_label")
            if target_label:
                _select_dropdown_item(target_in, target_label)

            line = payload.get("line_search") or {}
            try:
                rev_origin_in.value = _format_xyz(line.get("origin", [0, 0, 0]))
                rev_dir_in.value = _format_xyz(line.get("direction", [0, 0, 1]))
                rev_halflen_in.value = float(line.get("half_length", 10.0))
                rev_steps_in.value = int(line.get("steps", 5))
            except Exception:
                pass
            state["origin_auto_value"] = str(getattr(rev_origin_in, "value", "")).strip()
            state["origin_manual_override"] = True

            group_cfg = payload.get("group_revision") or {}
            state["group_current_members"] = list(group_cfg.get("current_members") or [])
            state["group_queue"] = list(group_cfg.get("queue") or [])
            method = str(group_cfg.get("method") or "CIS").upper()
            _select_dropdown_item(group_method_in, method)
            de_cfg = group_cfg.get("de") or {}
            try:
                group_de_max_eval_in.value = int(de_cfg.get("max_eval", 50))
                group_de_seed_in.value = int(de_cfg.get("seed", 42))
            except Exception:
                pass

            mode = payload.get("mode") or "Group Revision"
            _select_mode(mode)
            _refresh_group_texts()
            _refresh_auto_group_review()
            _refresh_mode_visibility()
            _invalidate_plan()
            return path

        def _generate_plots(silent=False):
            out_path = state.get("out_path") or os.path.join(output_dir, "results_wizard_optim.txt")
            if not os.path.isfile(out_path):
                if not silent:
                    ui.messageBox("No optimization results file found. Run and load results first.")
                return None
            token = state.get("active_run_token") or datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_dir = os.path.join(output_dir, "plots", token)
            try:
                if os.path.isdir(plot_dir):
                    shutil.rmtree(plot_dir)
                os.makedirs(plot_dir, exist_ok=True)
            except Exception:
                pass
            args = [out_path, "--output-dir", plot_dir]
            plan_path = state.get("plan_path")
            if plan_path and os.path.isfile(plan_path):
                args.extend(["--plan-json", plan_path])
            ok, stdout, stderr = _run_python_script_sync(
                state["plot_runner_script"],
                args,
                _log,
                timeout=300,
            )
            try:
                with open(os.path.join(plot_dir, "plot_stdout.txt"), "w", encoding="utf-8") as f:
                    f.write(stdout or "")
                with open(os.path.join(plot_dir, "plot_stderr.txt"), "w", encoding="utf-8") as f:
                    f.write(stderr or "")
            except Exception:
                pass
            if not ok:
                if not silent:
                    status_in.text = f"Plot generation failed.\n{(stderr or stdout)[:300]}"
                return None
            state["generated_plot_dir"] = plot_dir
            if not silent:
                status_in.text = f"Plots written -> {plot_dir}"
                try:
                    if sys.platform == "win32":
                        os.startfile(plot_dir)
                except Exception:
                    pass
            return plot_dir

        def _write_export_summary(export_dir, rows, best):
            plan = state.get("plan_summary") or {}
            lines = [
                "# KST Optimization Run Export",
                "",
                f"Exported: {datetime.now().isoformat(timespec='seconds')}",
                f"Method: {plan.get('method', 'candidate_matrix')}",
                f"Expected evaluations: {plan.get('expected_total', '')}",
                f"Actual evaluations: {len(rows)}",
                "",
            ]
            if best:
                lines.extend([
                    "## Best Candidate",
                    "",
                    f"Candidate: {best.get('candidate')}",
                    f"WTR: {best.get('WTR')}",
                    f"MRR: {best.get('MRR')}",
                    f"MTR: {best.get('MTR')}",
                    f"TOR: {best.get('TOR')}",
                    f"x: {best.get('x', [])}",
                    "",
                ])
            if plan.get("grouped"):
                lines.extend([
                    "## Groups",
                    "",
                    "CIS grid intervals use `steps + 1` samples across the full line-search span.",
                    "To search between two endpoints, use their midpoint as origin and half their distance as half-length.",
                    "",
                ])
                for i, group in enumerate(plan.get("groups") or [], start=1):
                    ss = group.get("search_space") or {}
                    members = ", ".join(_member_label(m) for m in group.get("members") or [])
                    lines.append(
                        f"- G{i}: {members}; origin={ss.get('origin')}; "
                        f"direction={ss.get('direction')}; half_length={ss.get('half_length')}; "
                        f"steps={ss.get('steps')}"
                    )
            summary_md = os.path.join(export_dir, "summary.md")
            with open(summary_md, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            summary_html = os.path.join(export_dir, "summary.html")
            with open(summary_html, "w", encoding="utf-8") as f:
                f.write("<html><body><pre>")
                f.write("\n".join(lines).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
                f.write("</pre></body></html>\n")

        def _export_run():
            out_path = state.get("out_path") or os.path.join(output_dir, "results_wizard_optim.txt")
            rows = state.get("result_rows") or _read_results_tsv(out_path)
            if not rows:
                ui.messageBox("No results are available to export. Run and load results first.")
                return None
            state["result_rows"] = rows
            best = state.get("best_candidate") or max(rows, key=lambda r: r["WTR"])
            state["best_candidate"] = best
            default_name = _default_export_folder_name(best)
            try:
                response = ui.inputBox(
                    "Export folder name",
                    "Export Optimization Run",
                    default_name,
                )
                if isinstance(response, tuple):
                    folder_name, cancelled = response
                    if cancelled:
                        return None
                else:
                    folder_name = response
            except Exception:
                folder_name = default_name
            folder_name = _safe_filename_part(folder_name, default_name)
            export_root = os.path.join(output_dir, "exports")
            export_dir = os.path.join(export_root, folder_name)
            suffix = 2
            while os.path.exists(export_dir):
                export_dir = os.path.join(export_root, f"{folder_name}_{suffix}")
                suffix += 1
            raw_dir = os.path.join(export_dir, "raw")
            tables_dir = os.path.join(export_dir, "tables")
            plots_export_dir = os.path.join(export_dir, "plots")
            os.makedirs(raw_dir, exist_ok=True)
            os.makedirs(tables_dir, exist_ok=True)

            def _copy_file(path, dest_dir=raw_dir, dest_name=None):
                if path and os.path.isfile(path):
                    shutil.copy2(path, os.path.join(dest_dir, dest_name or os.path.basename(path)))

            _copy_file(analysis_path)
            _copy_file(state.get("plan_path") or os.path.join(output_dir, "wizard_revision.json"))
            _copy_file(out_path)
            _copy_file(out_path + ".progress")
            _copy_file(state.get("stdout_path") or out_path + ".stdout.txt")
            _copy_file(state.get("stderr_path") or out_path + ".stderr.txt")
            _copy_file(log_path)
            for name in (
                "results_wizard.txt",
                "results_wizard.log",
                "results_wizard_detailed.json",
                "Result - wizard_input.html",
            ):
                _copy_file(os.path.join(output_dir, name))

            top_path = os.path.join(tables_dir, "top_results.tsv")
            with open(top_path, "w", encoding="utf-8") as f:
                f.write("rank\tcandidate\tWTR\tMRR\tMTR\tTOR\tx\n")
                for rank, row in enumerate(sorted(rows, key=lambda r: -r["WTR"]), start=1):
                    f.write(
                        f"{rank}\t{row['candidate']}\t{row['WTR']}\t{row['MRR']}\t"
                        f"{row['MTR']}\t{row['TOR']}\t{row.get('x', [])}\n"
                    )

            plot_dir = state.get("generated_plot_dir")
            if not plot_dir or not os.path.isdir(plot_dir):
                plot_dir = _generate_plots(silent=True)
            if plot_dir and os.path.isdir(plot_dir):
                shutil.copytree(plot_dir, plots_export_dir, dirs_exist_ok=True)

            _write_export_summary(export_dir, rows, best)
            status_in.text = f"Exported run -> {export_dir}"
            try:
                if sys.platform == "win32":
                    os.startfile(export_dir)
            except Exception:
                pass
            return export_dir

        def _draw_optimization_overlay(best):
            """Draw baseline and optimal constraint markers in a dedicated
            graphics group so we never clear the Analysis Wizard's
            constraint markers. The baseline is drawn in dim red and the
            optimal candidate in green, distinguished by both color and
            spatial position."""
            try:
                plan = state.get("plan_summary") or {}
                grouped = bool(plan.get("grouped"))
                cand_idx = int(best["candidate"]) - 1
                if grouped:
                    marker_pairs = _group_opt_markers(
                        analysis_input,
                        plan.get("groups") or [],
                        best.get("x") or [],
                    )
                    if not marker_pairs:
                        return
                else:
                    candidates = plan.get("candidates") or []
                    baseline = plan.get("baseline") or []
                    if cand_idx < 0 or cand_idx >= len(candidates):
                        return

                    baseline_loc = baseline[0:3] if len(baseline) >= 3 else [0, 0, 0]
                    baseline_ori = baseline[3:6] if len(baseline) >= 6 else [0, 0, 1]
                    opt_loc = candidates[cand_idx][0:3]
                    opt_ori = candidates[cand_idx][3:6]
                    marker_pairs = [(baseline_loc, opt_loc, opt_ori)]

                design = adsk.fusion.Design.cast(app.activeProduct)
                if not design:
                    return
                root = design.rootComponent
                # Clear any previous optimization-only graphics.
                to_delete = []
                for i in range(root.customGraphicsGroups.count):
                    grp = root.customGraphicsGroups.item(i)
                    if grp.id == "KstAnalysisOptimization":
                        to_delete.append(i)
                for i in reversed(to_delete):
                    root.customGraphicsGroups.item(i).deleteMe()
                group = root.customGraphicsGroups.add()
                group.id = "KstAnalysisOptimization"

                # Add both baseline and optimal markers to a single batch.
                # The baseline is drawn in dim red (180, 60, 60) and the
                # optimal candidate in green (60, 220, 60).
                for baseline_loc, opt_loc, ori in marker_pairs:
                    for loc, color_r, color_g, color_b in (
                        (baseline_loc, 180, 60, 60),
                        (opt_loc, 60, 220, 60),
                    ):
                        x, y, z = loc
                        dx, dy, dz = _norm3(ori)
                        p1 = adsk.core.Point3D.create(x, y, z)
                        p2 = adsk.core.Point3D.create(
                            x + dx * 10.0, y + dy * 10.0, z + dz * 10.0
                        )
                        pts = adsk.core.ObjectCollection.create()
                        pts.add(p1)
                        pts.add(p2)
                        try:
                            lines_obj = group.addLines(pts)
                            lines_obj.color = adsk.core.Color.create(
                                color_r, color_g, color_b, 255
                            )
                        except Exception:
                            pass
            except Exception as e:
                _log(f"overlay draw error: {e}")

        # ---------- Main-thread progress refresh ----------
        progress_custom_event = None
        try:
            progress_custom_event = app.registerCustomEvent(progress_event_id)
        except Exception as e:
            _log(f"progress custom event register failed: {e}")

        if progress_custom_event:
            class _ProgressEventHandler(adsk.core.CustomEventHandler):
                def __init__(self):
                    super().__init__()

                def notify(self, args):
                    try:
                        _refresh_progress_text()
                    except Exception as e:
                        _log(f"progress event FAIL {e}")

            progress_handler = _ProgressEventHandler()
            progress_custom_event.add(progress_handler)
            cls._handlers.append(progress_handler)

        # ---------- Event handler ----------
        class _InputChangedHandler(adsk.core.InputChangedEventHandler):
            def __init__(self):
                super().__init__()

            def notify(self, args):
                changed = args.input
                try:
                    if changed.id == "kst_optim_target":
                        selected_group = _selected_auto_group()
                        if selected_group:
                            _load_auto_group_target(selected_group)
                            _invalidate_plan()
                            return
                        mode = _dropdown_selected_name(mode_in)
                        is_group = mode.startswith("Group Revision")
                        has_current_group = bool(state.get("group_current_members"))
                        if not (is_group and has_current_group):
                            _set_origin_to_target_baseline(update_direction=not is_group)
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_rev_origin":
                        if not state.get("setting_origin_programmatically"):
                            current_origin = str(getattr(rev_origin_in, "value", "")).strip()
                            auto_origin = state.get("origin_auto_value")
                            state["origin_manual_override"] = bool(
                                current_origin and current_origin != auto_origin
                            )
                        _invalidate_plan()
                        return
                    if changed.id in (
                        "kst_optim_rev_dir",
                        "kst_optim_rev_halflen",
                        "kst_optim_rev_steps",
                        "kst_optim_group_de_max_eval",
                        "kst_optim_group_de_seed",
                    ):
                        _refresh_expected_text()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_mode":
                        _refresh_mode_visibility()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_group_method":
                        _refresh_mode_visibility()
                        _refresh_expected_text()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_pick_line_enable":
                        _refresh_mode_visibility()
                        return
                    if changed.id == "kst_optim_auto_group_accept" and getattr(auto_group_accept_action, "value", False):
                        auto_group_accept_action.value = False
                        _accept_current_auto_group()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_auto_group_skip" and getattr(auto_group_skip_action, "value", False):
                        auto_group_skip_action.value = False
                        _skip_current_auto_group()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_auto_group_accept_all" and getattr(auto_group_accept_all_action, "value", False):
                        auto_group_accept_all_action.value = False
                        _accept_all_auto_groups()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_group_add_member" and getattr(group_add_member_action, "value", False):
                        group_add_member_action.value = False
                        selected_group = _selected_auto_group()
                        if selected_group:
                            _load_auto_group_target(selected_group)
                            _invalidate_plan()
                            return
                        if not state.get("group_current_members"):
                            _set_origin_to_target_baseline(update_direction=False)
                        _add_selected_member_to_group()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_group_remove_member" and getattr(group_remove_member_action, "value", False):
                        group_remove_member_action.value = False
                        members = state.get("group_current_members") or []
                        if members:
                            members.pop()
                        if not members:
                            _set_origin_to_target_baseline(update_direction=False)
                        _refresh_group_texts()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_group_clear_members" and getattr(group_clear_members_action, "value", False):
                        group_clear_members_action.value = False
                        state["group_current_members"] = []
                        _set_origin_to_target_baseline(update_direction=False)
                        _refresh_group_texts()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_group_add" and getattr(group_add_action, "value", False):
                        group_add_action.value = False
                        if _add_current_group_to_queue():
                            status_in.text = "Group queued."
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_group_remove" and getattr(group_remove_action, "value", False):
                        group_remove_action.value = False
                        groups = state.get("group_queue") or []
                        if groups:
                            groups.pop()
                        _refresh_group_texts()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_group_clear" and getattr(group_clear_action, "value", False):
                        group_clear_action.value = False
                        state["group_queue"] = []
                        _refresh_group_texts()
                        _invalidate_plan()
                        return
                    if changed.id == "kst_optim_pick_line":
                        if pick_line_sel.selectionCount == 0:
                            return
                        try:
                            sketch_line = pick_line_sel.selection(0).entity
                            if not isinstance(sketch_line, adsk.fusion.SketchLine):
                                return

                            sketch = sketch_line.parentSketch
                            line_geom = sketch_line.geometry
                            start_pt = line_geom.startPoint
                            end_pt = line_geom.endPoint

                            transform = sketch.transform
                            start_model = start_pt.copy()
                            start_model.transformBy(transform)
                            end_model = end_pt.copy()
                            end_model.transformBy(transform)

                            # Fusion internal units are cm; convert to mm.
                            origin = [start_model.x * 10.0, start_model.y * 10.0, start_model.z * 10.0]
                            direction = [
                                end_model.x - start_model.x,
                                end_model.y - start_model.y,
                                end_model.z - start_model.z,
                            ]
                            length = math.sqrt(
                                direction[0]**2 + direction[1]**2 + direction[2]**2
                            ) * 10.0
                            if length < 1e-9:
                                status_in.text = "Selected sketch line has zero length."
                                return
                            direction = [direction[0] / length, direction[1] / length, direction[2] / length]

                            rev_origin_in.value = "{:.4g}, {:.4g}, {:.4g}".format(*origin)
                            rev_dir_in.value = "{:.4g}, {:.4g}, {:.4g}".format(*direction)
                            rev_halflen_in.value = length / 2.0
                            status_in.text = (
                                f"Line: origin=({origin[0]:.2f},{origin[1]:.2f},{origin[2]:.2f}) "
                                f"dir=({direction[0]:.2f},{direction[1]:.2f},{direction[2]:.2f}) "
                                f"len={length:.2f}"
                            )
                            _invalidate_plan()
                            try:
                                pick_line_sel.clearSelection()
                            except Exception:
                                pass
                            try:
                                pick_line_enable_in.value = False
                                _refresh_mode_visibility()
                            except Exception:
                                pass
                            _log(f"pick_line OK origin={origin} dir={direction} len={length:.4f}")
                        except Exception as e:
                            status_in.text = f"Failed to read sketch line: {e}"
                            _log(f"pick_line FAIL {e}")
                        return
                    if changed.id == "kst_optim_gen" and getattr(gen_action, "value", False):
                        gen_action.value = False
                        in_path = _write_plan()
                        if in_path:
                            state["plan_path"] = in_path
                            status_in.text = f"Plan saved -> {os.path.basename(in_path)}"
                        return
                    if changed.id == "kst_optim_run" and getattr(run_action, "value", False):
                        run_action.value = False
                        mode = _dropdown_selected_name(mode_in)
                        has_group_setup = bool(
                            state.get("group_queue") or state.get("group_current_members")
                        )
                        should_regenerate = (
                            mode.startswith("Group Revision")
                            or has_group_setup
                            or not state.get("plan_path")
                        )
                        if should_regenerate:
                            in_path = _write_plan()
                            if not in_path:
                                return
                            state["plan_path"] = in_path
                        _run()
                        return
                    if changed.id == "kst_optim_cancel" and getattr(cancel_action, "value", False):
                        cancel_action.value = False
                        proc = state.get("subprocess")
                        if proc and proc.poll() is None:
                            try:
                                proc.terminate()
                                try:
                                    proc.wait(timeout=3)
                                except Exception:
                                    try:
                                        proc.kill()
                                    except Exception:
                                        pass
                                state["last_stderr"] = "Cancelled by user."
                                status_in.text = "Cancelled."
                                progress_in.text = "Cancelled."
                                _fire_progress_event()
                            except Exception:
                                pass
                        return
                    if changed.id == "kst_optim_load" and getattr(load_action, "value", False):
                        load_action.value = False
                        _refresh_progress_text()
                        _load_results()
                        return
                    if changed.id == "kst_optim_plot" and getattr(plot_action, "value", False):
                        plot_action.value = False
                        _generate_plots(silent=False)
                        return
                    if changed.id == "kst_optim_export" and getattr(export_action, "value", False):
                        export_action.value = False
                        _export_run()
                        return
                    if changed.id == "kst_optim_save_cfg" and getattr(save_cfg_action, "value", False):
                        save_cfg_action.value = False
                        path = _save_optimization_config()
                        if path:
                            status_in.text = f"Config saved -> {os.path.basename(path)}"
                        return
                    if changed.id == "kst_optim_load_cfg" and getattr(load_cfg_action, "value", False):
                        load_cfg_action.value = False
                        path = _load_optimization_config()
                        if path:
                            status_in.text = f"Config loaded -> {os.path.basename(path)}"
                        return
                except Exception as e:
                    try:
                        status_in.text = f"Error: {e}"
                        _log(f"input_changed FAIL {e}")
                    except Exception:
                        pass

        ic_handler = _InputChangedHandler()
        cmd.inputChanged.add(ic_handler)
        cls._handlers.append(ic_handler)

        class _DestroyHandler(adsk.core.CommandEventHandler):
            def __init__(self):
                super().__init__()

            def notify(self, args):
                try:
                    proc = state.get("subprocess")
                    if proc and proc.poll() is None:
                        proc.terminate()
                except Exception:
                    pass
                try:
                    app.unregisterCustomEvent(progress_event_id)
                except Exception:
                    pass

        destroy_handler = _DestroyHandler()
        cmd.destroy.add(destroy_handler)
        cls._handlers.append(destroy_handler)


def _format_baseline_summary(analysis_input, analysis_path, targets):
    if not targets:
        if not analysis_input or not os.path.isfile(analysis_path):
            return "(No wizard_input.json found. Run Analysis Wizard first.)"
        return "(Loaded analysis input but it has no constraints.)"
    n_pt = len(analysis_input.get("point_contacts") or [])
    n_pin = len(analysis_input.get("pins") or [])
    n_lin = len(analysis_input.get("lines") or [])
    n_pln = len(analysis_input.get("planes") or [])
    return (
        f"Loaded {os.path.basename(analysis_path)}: "
        f"{n_pt} points, {n_pin} pins, {n_lin} lines, {n_pln} planes "
        f"({len(targets)} targets)."
    )


# Public convenience used by the Analysis dialog "Optimize selected" button.
def open_optimization_with_target(target_label):
    """Programmatically open the optimization command pre-targeting target_label."""
    app = adsk.core.Application.get()
    ui = app.userInterface
    cmd_def = ui.commandDefinitions.itemById("KstAnalysis_OptimWizard")
    if not cmd_def:
        ui.messageBox("Optimization Wizard command is not registered.")
        return
    # Stash the desired target in a module attribute the command will read on
    # construction. (Fusion command APIs don't have a clean way to pass args.)
    OptimizationCommand._pending_target_label = target_label
    cmd_def.execute()
