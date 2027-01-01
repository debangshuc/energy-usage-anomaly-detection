"""Write or verify the frozen v1 report hash manifest (M19).

Usage:
    python scripts/frozen_guard.py --write   # create reports/v1_frozen_hashes.json
    python scripts/frozen_guard.py           # verify frozen v1 files against the manifest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_anomaly.frozen_guard import verify_frozen_manifest, write_frozen_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the manifest from current files")
    args = parser.parse_args(argv)
    if args.write:
        manifest = write_frozen_manifest()
        print(f"wrote {len(manifest['files'])} hashes (tag {manifest['frozen_tag']}, commit {manifest['frozen_commit']})")
        return 0
    result = verify_frozen_manifest()
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
