"""Helpers for extracting revision search settings from legacy MATLAB cases."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from kst_rating_tool.optimization.revision import RevisionConfig


def parse_revision_config_from_mfile(text: str) -> dict[str, Any] | None:
    """Extract grp_members, grp_rev_type, grp_srch_spc from MATLAB .m text."""
    lines = []
    for line in text.splitlines():
        idx = line.find("%")
        if idx >= 0:
            line = line[:idx]
        line = line.strip()
        if line:
            lines.append(line)
    content = "\n".join(lines)

    m_members = re.search(r"grp_members\s*=\s*\[([^\]]+)\]\s*;", content)
    m_rev_type = re.search(r"grp_rev_type\s*=\s*\[([^\]]+)\]\s*;", content)
    m_srch = re.search(r"grp_srch_spc\s*=\s*\[([^\]]+)\]\s*;", content, re.DOTALL)

    if not (m_members and m_rev_type and m_srch):
        return None

    members = _parse_matlab_matrix(m_members.group(1))
    rev_types = _parse_matlab_matrix(m_rev_type.group(1))
    srch_raw = _parse_matlab_matrix(m_srch.group(1))

    if not members or not rev_types:
        return None

    return {
        "grp_members": members,
        "grp_rev_type": [int(r[0]) for r in rev_types],
        "grp_srch_spc": srch_raw,
    }


def build_revision_config(rev_data: dict[str, Any], cs) -> RevisionConfig:
    """Build RevisionConfig from parsed MATLAB revision data."""
    grp_members = []
    grp_rev_type_list = []
    grp_srch_spc = []

    for i, members_row in enumerate(rev_data["grp_members"]):
        rev_type = int(rev_data["grp_rev_type"][i])
        srch_spc = rev_data["grp_srch_spc"][i] if i < len(rev_data["grp_srch_spc"]) else []

        global_indices = []
        for idx in members_row:
            idx = int(idx)
            if idx == 0:
                continue
            global_indices.append(idx)

        if not global_indices:
            continue

        grp_members.append(np.array(global_indices, dtype=np.int_))
        grp_rev_type_list.append(rev_type)
        grp_srch_spc.append(np.array(srch_spc, dtype=float))

    grp_rev_type = np.array(grp_rev_type_list, dtype=np.int_)
    return RevisionConfig(
        grp_members=grp_members,
        grp_rev_type=grp_rev_type,
        grp_srch_spc=grp_srch_spc,
    )


def _parse_matlab_matrix(s: str) -> list[list[float]]:
    rows = []
    for row_str in s.split(";"):
        row_str = row_str.strip()
        if not row_str:
            continue
        vals = []
        for v in row_str.replace(",", " ").split():
            v = v.strip()
            if not v:
                continue
            try:
                vals.append(float(v))
            except ValueError:
                pass
        if vals:
            rows.append(vals)
    return rows
