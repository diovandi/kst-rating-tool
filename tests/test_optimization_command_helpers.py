from __future__ import annotations

import sys
import types
from pathlib import Path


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


def _add_addin_path():
    addin = Path(__file__).resolve().parents[1] / "fusion360_addin" / "KstAnalysis"
    addin_str = str(addin)
    if addin_str not in sys.path:
        sys.path.insert(0, addin_str)


_install_fusion_stubs()
_add_addin_path()

from commands import optimization_command as oc  # noqa: E402


def _sample_analysis_input():
    return {
        "version": 2,
        "point_contacts": [
            [1.0004, 2.0004, 3.0004, 0, 0, 1],
            [10.0, 0.0, 0.0, 0, 0, 1],
        ],
        "pins": [
            [1.00049, 2.00049, 3.00049, 0, 1, 0],
        ],
        "lines": [
            [1.00045, 2.00045, 3.00045, 1, 0, 0, 0, 0, 1, 20],
        ],
        "planes": [
            [10.0016, 0.0, 0.0, 0, 0, 1, 1, 1, 0, 0, 10, 0, 1, 0, 10],
        ],
    }


def test_detect_coordinate_groups_mixed_constraint_types():
    groups = oc._detect_coordinate_groups(_sample_analysis_input())

    assert len(groups) == 1
    group = groups[0]
    assert group["member_text"] == "P1, PIN1, LINE1"
    assert group["members"] == [
        {"type": "point", "index": 1, "label": "P1 Point  loc=(1.0, 2.0, 3.0)", "short_label": "P1"},
        {"type": "pin", "index": 1, "label": "PIN1  loc=(1.0, 2.0, 3.0)", "short_label": "PIN1"},
        {"type": "line", "index": 1, "label": "LINE1  loc=(1.0, 2.0, 3.0)", "short_label": "LINE1"},
    ]


def test_detect_coordinate_groups_uses_millimeter_rounding():
    data = {
        "point_contacts": [
            [0.0004, 0.0, 0.0, 0, 0, 1],
            [0.00049, 0.0, 0.0, 0, 0, 1],
            [0.0016, 0.0, 0.0, 0, 0, 1],
        ],
        "pins": [],
        "lines": [],
        "planes": [],
    }

    groups = oc._detect_coordinate_groups(data)

    assert len(groups) == 1
    assert group_member_short_labels(groups[0]) == ["P1", "P2"]


def test_expected_group_eval_total_for_cis_and_de():
    groups = [
        {"search_space": {"steps": 10}},
        {"search_space": {"steps": 5}},
    ]

    assert oc._expected_group_eval_total(groups, "CIS", 50) == 66
    assert oc._expected_group_eval_total(groups, "DE", 50) == 50


def test_expected_group_eval_total_matches_four_group_cis_screenshot():
    groups = [{"search_space": {"steps": 5}} for _ in range(4)]

    assert oc._expected_group_eval_total(groups, "CIS", 50) == 1296


def test_default_export_folder_name_uses_best_wtr():
    name = oc._default_export_folder_name({"WTR": 2.9222})

    assert "group_revision_WTR_2.922" in name


def test_optimization_config_payload_round_trips_group_settings():
    payload = oc._optimization_config_payload(
        mode="Group Revision",
        target_label="P1 Point",
        origin=[1, 2, 3],
        direction=[0, 1, 0],
        half_length=12.5,
        steps=5,
        group_current_members=[{"type": "point", "index": 1}],
        group_queue=[
            {
                "name": "Group 1",
                "members": [{"type": "point", "index": 1}],
                "search_space": {"type": "line", "steps": 5},
            }
        ],
        group_method="DE",
        de_max_eval=50,
        de_seed=42,
        accepted_auto_group_ids={"auto_group_1"},
    )

    assert payload["mode"] == "Group Revision"
    assert payload["line_search"]["steps"] == 5
    assert payload["group_revision"]["method"] == "DE"
    assert payload["group_revision"]["de"] == {"max_eval": 50, "seed": 42}
    assert payload["group_revision"]["accepted_auto_group_ids"] == ["auto_group_1"]


def test_run_python_script_sync_tries_next_interpreter_after_nonzero(tmp_path, monkeypatch):
    marker = tmp_path / "marker.txt"
    script = tmp_path / "flaky.py"
    script.write_text(
        "\n".join(
            [
                "from pathlib import Path",
                "import sys",
                "marker = Path(sys.argv[1])",
                "if not marker.exists():",
                "    marker.write_text('first')",
                "    print('missing package', file=sys.stderr)",
                "    raise SystemExit(3)",
                "print('ok')",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(oc, "_python_candidates", lambda: [sys.executable, sys.executable])

    ok, stdout, stderr = oc._run_python_script_sync(str(script), [str(marker)], lambda _msg: None)

    assert ok is True
    assert "ok" in stdout
    assert marker.read_text(encoding="utf-8") == "first"


def test_enumerate_constraint_targets_is_unchanged_for_single_targets():
    targets = oc._enumerate_constraint_targets(_sample_analysis_input())

    assert targets[:3] == [
        ("P1 Point  loc=(1.0, 2.0, 3.0)", "point", 1),
        ("P2 Point  loc=(10.0, 0.0, 0.0)", "point", 2),
        ("PIN1  loc=(1.0, 2.0, 3.0)", "pin", 1),
    ]


def group_member_short_labels(group):
    return [member["short_label"] for member in group["members"]]
