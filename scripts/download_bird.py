"""Download and unpack the BIRD dev set into data/bird/dev.

Usage:  uv run python scripts/download_bird.py

Resulting layout:
    data/bird/dev/dev.json                 # questions, evidence, gold SQL
    data/bird/dev/dev_tables.json          # schema metadata
    data/bird/dev/dev_databases/<db_id>/<db_id>.sqlite
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from querycraft.config import load_settings

URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"Already downloaded: {dest}")
        return
    tmp = dest.with_suffix(".part")
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def extract(zip_path: Path, out_dir: Path) -> None:
    print(f"Extracting {zip_path.name}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)  # zipfile strips absolute paths and '..' components


def main() -> None:
    bird_dir = load_settings().data_dir / "bird"
    dev_dir = bird_dir / "dev"
    if (dev_dir / "dev.json").exists() and (dev_dir / "dev_databases").is_dir():
        print(f"BIRD dev already set up at {dev_dir}")
        return

    raw_dir = bird_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    outer_zip = raw_dir / "dev.zip"
    download(URL, outer_zip)

    unpack_dir = raw_dir / "unpacked"
    if unpack_dir.exists():
        shutil.rmtree(unpack_dir)
    extract(outer_zip, unpack_dir)

    # The outer zip holds one folder (e.g. dev_20240627/) with the JSON files and a
    # nested dev_databases.zip.
    dev_json = next(unpack_dir.rglob("dev.json"), None)
    if dev_json is None:
        sys.exit("dev.json not found in the archive; the BIRD release layout may have changed.")
    src = dev_json.parent

    dev_dir.mkdir(parents=True, exist_ok=True)
    for name in ("dev.json", "dev_tables.json"):
        shutil.copy2(src / name, dev_dir / name)

    inner_zip = src / "dev_databases.zip"
    if inner_zip.exists():
        extract(inner_zip, dev_dir)
    elif (src / "dev_databases").is_dir():
        shutil.copytree(src / "dev_databases", dev_dir / "dev_databases", dirs_exist_ok=True)
    else:
        sys.exit("dev_databases not found in the archive.")

    shutil.rmtree(unpack_dir)
    shutil.rmtree(dev_dir / "__MACOSX", ignore_errors=True)  # macOS zip junk
    dbs = sorted(p.name for p in (dev_dir / "dev_databases").iterdir() if p.is_dir())
    print(f"Done. {len(dbs)} databases in {dev_dir / 'dev_databases'}:")
    print("  " + ", ".join(dbs))


if __name__ == "__main__":
    main()
