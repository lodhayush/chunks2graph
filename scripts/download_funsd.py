#!/usr/bin/env python3
"""Download and extract the FUNSD dataset into ./data/funsd.

FUNSD (Form Understanding in Noisy Scanned Documents) is a third-party dataset
released by Jaume et al. (ICDAR-OST 2019) and is therefore NOT bundled with this
repository. Run this script once to fetch it:

    python scripts/download_funsd.py

The expected final layout (consumed by funsd_graph_builder.py) is:

    data/funsd/dataset/
        training_data/{annotations,images}/   # 149 / 150 docs
        testing_data/{annotations,images}/     #  50 /  50 docs

Project page : https://guillaumejaume.github.io/FUNSD/
"""

import os
import sys
import shutil
import tempfile
import urllib.request
import zipfile

FUNSD_URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"

# Repo root is the parent of this scripts/ directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_DIR = os.path.join(REPO_ROOT, "data", "funsd")
SENTINEL = os.path.join(TARGET_DIR, "dataset", "testing_data", "annotations")


def _progress(block_num, block_size, total_size):
    if total_size <= 0:
        return
    downloaded = block_num * block_size
    pct = min(100, downloaded * 100 // total_size)
    mb = downloaded / (1024 * 1024)
    total_mb = total_size / (1024 * 1024)
    sys.stdout.write(f"\r    ↓ {pct:3d}%  ({mb:6.1f} / {total_mb:6.1f} MB)")
    sys.stdout.flush()


def _count(path):
    return len(os.listdir(path)) if os.path.isdir(path) else 0


def main():
    print("=" * 55)
    print("FUNSD Dataset Downloader")
    print("=" * 55)

    if os.path.isdir(SENTINEL) and _count(SENTINEL) > 0:
        print(f"✅ FUNSD already present at {TARGET_DIR} — nothing to do.")
        return

    os.makedirs(TARGET_DIR, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = os.path.join(tmp, "funsd.zip")
        print(f"⏳ Downloading from {FUNSD_URL}")
        urllib.request.urlretrieve(FUNSD_URL, zip_path, _progress)
        print("\n    ✅ Download complete.")

        print("⏳ Extracting...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(TARGET_DIR)

    # Some archives ship a macOS resource fork — remove it if present.
    macosx = os.path.join(TARGET_DIR, "__MACOSX")
    if os.path.isdir(macosx):
        shutil.rmtree(macosx, ignore_errors=True)

    base = os.path.join(TARGET_DIR, "dataset")
    print("\n📊 Extracted dataset:")
    for split in ("training_data", "testing_data"):
        ann = _count(os.path.join(base, split, "annotations"))
        img = _count(os.path.join(base, split, "images"))
        print(f"   {split:<14} annotations={ann:<4} images={img}")

    if not (os.path.isdir(SENTINEL) and _count(SENTINEL) > 0):
        print("\n❌ Extraction did not produce the expected layout.")
        print(f"   Check the contents of {TARGET_DIR}")
        sys.exit(1)

    print(f"\n✅ FUNSD ready at {os.path.join(TARGET_DIR, 'dataset')}")


if __name__ == "__main__":
    main()
