"""Fetch the REFIT cleaned CSVs used by this project into data/raw/refit/.

Houses 1 (primary), 2 and 5 (holdout) are downloaded from Zenodo record 5063428
(DOI 10.5281/zenodo.5063428, CC BY 4.0) and verified against the published MD5s.

Raw files are large (~300-435 MB each) and stay OUT of git. The 1-min resampled
Parquet built from them (data/refit_1min/) is what is tracked (decision D33).

Usage:
    python scripts/fetch_refit.py            # fetch missing houses, verify all
    python scripts/fetch_refit.py --force    # re-download even if present
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "refit"

HOUSES: dict[int, dict[str, object]] = {
    1: {
        "filename": "CLEAN_House1.csv",
        "bytes": 400_840_083,
        "md5": "f5336d80c700f866af0d997ea8d39146",
        "url": "https://zenodo.org/records/5063428/files/CLEAN_House1.csv?download=1",
    },
    2: {
        "filename": "CLEAN_House2.csv",
        "bytes": 325_391_201,
        "md5": "13957fd139bf8f6ba8bceea36e85bb3d",
        "url": "https://zenodo.org/records/5063428/files/CLEAN_House2.csv?download=1",
    },
    5: {
        "filename": "CLEAN_House5.csv",
        "bytes": 435_272_416,
        "md5": "03938c844fdb09d787eb637bcf65f956",
        "url": "https://zenodo.org/records/5063428/files/CLEAN_House5.csv?download=1",
    },
}

README_URL = "https://pure.strath.ac.uk/ws/portalfiles/portal/62090183/CLEAN_READ_ME_081116.txt"
README_NAME = "CLEAN_READ_ME_081116.txt"


def md5_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_bytes: int | None = None) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 300)) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    if expected_bytes is not None and tmp.stat().st_size != expected_bytes:
        raise RuntimeError(f"size mismatch for {dest.name}: {tmp.stat().st_size} != {expected_bytes}")
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if file exists")
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for house, meta in HOUSES.items():
        dest = RAW_DIR / str(meta["filename"])
        needs = args.force or not dest.exists()
        if not needs and dest.stat().st_size != meta["bytes"]:
            needs = True
        if not needs and md5_of(dest) != meta["md5"]:
            needs = True
        if needs:
            print(f"[house {house}] downloading {meta['filename']} ...", flush=True)
            download(str(meta["url"]), dest, int(meta["bytes"]))
        got = md5_of(dest)
        ok = got == meta["md5"]
        print(f"[house {house}] {dest.name}: {dest.stat().st_size} bytes md5={got} {'OK' if ok else 'MISMATCH'}")
        failures += 0 if ok else 1

    readme = RAW_DIR / README_NAME
    if args.force or not readme.exists():
        download(README_URL, readme)
    print(f"[readme] {readme.name}: {'saved' if readme.exists() else 'missing'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
