"""Guard tests for frozen v1 files and the hash manifest (M19)."""

from __future__ import annotations

import json
from pathlib import Path

from energy_anomaly.config import REPO_ROOT
from energy_anomaly.frozen_guard import (
    FROZEN_COMMIT,
    FROZEN_TAG,
    FROZEN_V1_FILES,
    MANIFEST_REL,
    verify_frozen_manifest,
    write_frozen_manifest,
)


def test_frozen_manifest_metadata_and_all_v1_files_present():
    manifest_path = REPO_ROOT / MANIFEST_REL
    if not manifest_path.exists():
        raise AssertionError(f"missing frozen hash manifest {MANIFEST_REL}; run scripts/frozen_guard.py --write")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["frozen_tag"] == FROZEN_TAG
    assert manifest["frozen_commit"] == FROZEN_COMMIT
    assert set(FROZEN_V1_FILES).issubset(set(manifest["files"]))
    # every gate-listed frozen v1 artifact is covered
    for required in (
        "reports/final_results.json", "reports/final_results.csv", "reports/final_results.md",
        "reports/final_summary.png", "reports/freeze_manifest.json",
        "reports/real_flag_review.csv", "reports/real_flag_review.md", "reports/real_flag_review.json",
        "reports/results.json", "reports/results.csv", "reports/results.md",
        "reports/injections/tune_manifest.json", "reports/injections/holdout_manifest.json",
    ):
        assert required in manifest["files"], required


def test_frozen_v1_files_are_byte_unchanged():
    """M19 guard: the frozen v1 evidence must match the hash manifest exactly."""
    result = verify_frozen_manifest()
    assert result["ok"] is True, f"frozen v1 files changed: {result['mismatches']}"
    assert result["checked"] >= len(FROZEN_V1_FILES)


def test_verify_detects_tamper_missing_and_manifest_absence(tmp_path):
    (tmp_path / "reports").mkdir()
    a = tmp_path / "reports" / "a.txt"
    b = tmp_path / "reports" / "b.bin"
    a.write_text("original", encoding="utf-8")
    b.write_bytes(b"\x00\x01\x02")
    manifest_path = tmp_path / MANIFEST_REL
    manifest = write_frozen_manifest(
        manifest_path=manifest_path, files=["reports/a.txt", "reports/b.bin"], root=tmp_path
    )
    assert set(manifest["files"]) == {"reports/a.txt", "reports/b.bin"}
    assert verify_frozen_manifest(manifest_path=manifest_path, root=tmp_path)["ok"] is True

    # tamper with one file
    a.write_text("tampered", encoding="utf-8")
    res = verify_frozen_manifest(manifest_path=manifest_path, root=tmp_path)
    assert res["ok"] is False and len(res["mismatches"]) == 1
    assert res["mismatches"][0]["file"] == "reports/a.txt"

    # restore, then delete the other file
    a.write_text("original", encoding="utf-8")
    b.unlink()
    res2 = verify_frozen_manifest(manifest_path=manifest_path, root=tmp_path)
    assert res2["ok"] is False and res2["mismatches"][0] == {"file": "reports/b.bin", "reason": "missing"}

    # missing manifest
    res3 = verify_frozen_manifest(manifest_path=tmp_path / "nope.json", root=tmp_path)
    assert res3["ok"] is False and "manifest missing" in res3["mismatches"][0]["reason"]
