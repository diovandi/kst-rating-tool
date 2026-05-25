"""Hash-based result cache for the wizard analysis pipeline.

When the user runs Analyze with an unchanged constraint set, this cache returns
the previous result without re-running ``analyze_constraints_detailed`` (which
takes ~2.4s for printer-class assemblies).

The cache key is a SHA-256 of a canonicalized form of the wizard v2 JSON input.
Constraint arrays are not reordered (their order is semantically meaningful),
but floats are rounded to a fixed precision and JSON keys are sorted to make
the hash robust to whitespace, indentation, and float-printing differences.

Cache layout::

    <cache_root>/<sha256-hex>/
      input_canonical.json     # for inspection/debugging
      details_detailed.json    # cached payload (same shape as on cache miss)
      results_wizard.txt       # cached TSV output
      Result - <stem>.html     # cached MATLAB-style report

On hit, the three output files are copied to the user-supplied output paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

CACHE_VERSION = 1
FLOAT_PRECISION = 12  # decimal places retained in canonicalization
CANONICAL_FILE = "input_canonical.json"
DETAIL_FILE = "details_detailed.json"
TSV_FILE = "results_wizard.txt"


def _round_floats(obj: Any) -> Any:
    """Recursively round floats to FLOAT_PRECISION decimals.

    Absorbs round-trip noise (e.g., ``0.1 + 0.2`` vs ``0.3``) and normalizes
    sentinel values like ``-0.0`` to ``0.0``. Lists keep their order — the
    constraint arrays are semantically ordered.
    """
    if isinstance(obj, float):
        rounded = round(obj, FLOAT_PRECISION)
        return 0.0 if rounded == 0.0 else rounded  # collapse -0.0 → 0.0
    if isinstance(obj, dict):
        return {k: _round_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v) for v in obj]
    return obj


def canonicalize_input(data: dict) -> str:
    """Return a stable canonical JSON string for hashing.

    Only the constraint-bearing fields are retained; transient keys (paths,
    timestamps, or a future ``options`` block that doesn't affect the result)
    are stripped.
    """
    payload = {
        "cache_version": CACHE_VERSION,
        "version": data.get("version", 2),
        "point_contacts": data.get("point_contacts", []) or [],
        "pins": data.get("pins", []) or [],
        "lines": data.get("lines", []) or [],
        "planes": data.get("planes", []) or [],
    }
    payload = _round_floats(payload)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def compute_hash(canonical_str: str) -> str:
    """SHA-256 hex digest of a canonical JSON string."""
    return hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()


def default_cache_root() -> Path:
    """Default cache directory.

    Mirrors the wizard's output-dir logic: ``~/Documents/KstAnalysis/cache``
    on Windows (where the add-in writes its other artifacts), ``~/.kst_cache``
    on other platforms.
    """
    if sys.platform == "win32":
        documents = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Documents"
        return documents / "KstAnalysis" / "cache"
    return Path.home() / ".kst_cache"


def cache_entry_dir(hash_str: str, cache_root: Path | None = None) -> Path:
    """Return the directory where a single hash's outputs live."""
    root = cache_root if cache_root is not None else default_cache_root()
    return root / hash_str


def load_cached_outputs(
    hash_str: str,
    output_tsv: Path,
    detail_json: Path,
    html_path: Path | None = None,
    cache_root: Path | None = None,
) -> bool:
    """Copy cached outputs into the user's target paths if a hit exists.

    Returns ``True`` on a hit, ``False`` on a miss. On miss, no destination
    files are touched. On hit, parent dirs of the destination paths are
    created as needed.
    """
    entry = cache_entry_dir(hash_str, cache_root)
    cached_detail = entry / DETAIL_FILE
    cached_tsv = entry / TSV_FILE
    if not (cached_detail.is_file() and cached_tsv.is_file()):
        return False

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    detail_json.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached_tsv, output_tsv)
    shutil.copyfile(cached_detail, detail_json)

    if html_path is not None:
        cached_html = _find_cached_html(entry)
        if cached_html is not None:
            html_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached_html, html_path)

    return True


def save_cached_outputs(
    hash_str: str,
    canonical_str: str,
    output_tsv: Path,
    detail_json: Path,
    html_path: Path | None = None,
    cache_root: Path | None = None,
) -> Path:
    """Copy a fresh analysis's outputs into the cache.

    Best-effort: any IOError is swallowed by the caller (caching is never
    allowed to break the user's run). Returns the cache entry directory.
    """
    entry = cache_entry_dir(hash_str, cache_root)
    entry.mkdir(parents=True, exist_ok=True)

    (entry / CANONICAL_FILE).write_text(canonical_str, encoding="utf-8")
    if output_tsv.is_file():
        shutil.copyfile(output_tsv, entry / TSV_FILE)
    if detail_json.is_file():
        shutil.copyfile(detail_json, entry / DETAIL_FILE)
    if html_path is not None and html_path.is_file():
        shutil.copyfile(html_path, entry / html_path.name)

    return entry


def clear_cache(cache_root: Path | None = None) -> int:
    """Delete all cache entries. Returns the number of entries removed."""
    root = cache_root if cache_root is not None else default_cache_root()
    if not root.is_dir():
        return 0
    n = 0
    for child in root.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
            n += 1
    return n


def _find_cached_html(entry: Path) -> Path | None:
    for child in entry.iterdir():
        if child.suffix.lower() == ".html":
            return child
    return None
