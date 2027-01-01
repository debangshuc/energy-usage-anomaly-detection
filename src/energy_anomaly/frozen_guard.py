"""Immutability guard for the frozen v1 reports (M19).

A small tracked manifest records SHA-256 hashes of the v1 files that must never change
(frozen evaluation outputs, freeze manifest, real-flag review, tune comparison, injection
manifests). Tests and later Phase 2 milestones verify against it before/after changes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from energy_anomaly.config import REPO_ROOT
from energy_anomaly.store import utc_now_iso

MANIFEST_REL = "reports/v1_frozen_hashes.json"
FROZEN_TAG = "v1.0-frozen"
FROZEN_COMMIT = "d17faba"

FROZEN_V1_FILES: tuple[str, ...] = (
    "reports/final_results.json",
    "reports/final_results.csv",
    "reports/final_results.md",
    "reports/final_summary.png",
    "reports/freeze_manifest.json",
    "reports/real_flag_review.csv",
    "reports/real_flag_review.md",
    "reports/real_flag_review.json",
    "reports/results.json",
    "reports/results.csv",
    "reports/results.md",
    "reports/injections/tune_manifest.json",
    "reports/injections/tune_events.csv",
    "reports/injections/holdout_manifest.json",
    "reports/injections/holdout_events.csv",
    "reports/injections/summary.json",
    "reports/baseline_comparison.png",
    "reports/feature_importance.csv",
    "reports/feature_importance.png",
    "reports/model_training.json",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_frozen_manifest(
    manifest_path: str | Path | None = None,
    files: Sequence[str] = FROZEN_V1_FILES,
    root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Write the v1 hash manifest (paths relative to ``root``)."""
    base = Path(root)
    manifest_file = Path(manifest_path) if manifest_path is not None else base / MANIFEST_REL
    entries: dict[str, Any] = {}
    for rel in files:
        p = base / rel
        if not p.exists():
            raise FileNotFoundError(f"frozen file missing: {p}")
        entries[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest = {
        "schema": 1,
        "frozen_tag": FROZEN_TAG,
        "frozen_commit": FROZEN_COMMIT,
        "generated_at": utc_now_iso(),
        "note": (
            "SHA-256 hashes of frozen v1.0 artifacts. Any change means v1 evidence was altered; "
            "new work must write to new paths (e.g. reports/v2/, reports/v1_uncertainty.*)."
        ),
        "files": entries,
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_frozen_manifest(
    manifest_path: str | Path | None = None,
    root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify frozen v1 files against the manifest; returns {ok, mismatches, checked}."""
    base = Path(root)
    manifest_file = Path(manifest_path) if manifest_path is not None else base / MANIFEST_REL
    if not manifest_file.exists():
        return {"ok": False, "mismatches": [{"file": str(manifest_file), "reason": "manifest missing"}], "checked": 0}
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for rel, meta in (manifest.get("files") or {}).items():
        checked += 1
        p = base / rel
        if not p.exists():
            mismatches.append({"file": rel, "reason": "missing"})
            continue
        actual = sha256_file(p)
        if actual != meta.get("sha256") or p.stat().st_size != meta.get("bytes"):
            mismatches.append({"file": rel, "expected": meta.get("sha256"), "actual": actual})
    return {"ok": len(mismatches) == 0, "mismatches": mismatches, "checked": checked}
