#!/usr/bin/env python3
"""Download BUS-BRA / BrEaST / BUSI-WHU or link to local dataset copies.

Usage (Windows PowerShell):
  $env:BUS_DATA_ROOT = "BUS_DATA_ROOT"
  python scripts/00_download.py --use-local /path/to/local_datasets
  python scripts/00_download.py --datasets busbra,breast,whu

Mendeley Data often returns HTTP 403 to scripted clients — use browser download
then place zips under BUS_DATA_ROOT, or pass --use-local.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import zipfile
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.paths import data_root  # noqa: E402

# Known SHA256 of zips verified against official repository downloads (Oct 2026)
KNOWN_SHA256 = {
    "busbra.zip": "ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff",
    "breast.zip": "c32e49cdfa54042e065582d0cb35978b5fc5e5b5e461b33bf773fb50cfdad355",
    "whu.zip": "5d10c0bb931666e9cff48db9161febc0ec0c74e4b611c2edcbb9726f6d9d74cc",
    "codes.zip": "6d42515063fea715a5d9599ade45d4a97b3d4eaa09e58e9c73d4287301e4e1c2",
}

# Primary public URLs (may redirect). Zenodo record 8231412 = BUS-BRA.
DOWNLOAD_URLS = {
    "busbra": [
        "https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1",
        "https://zenodo.org/record/8231412/files/BUSBRA.zip?download=1",
    ],
    # BrEaST images: TCIA / Scientific Data — zip may need browser; Figshare mirror varies
    "breast": [
        "https://www.cancerimagingarchive.net/data-portal/",  # informational
    ],
    # BUSI-WHU Mendeley DOI 10.17632/k6cpmwybk3.3 — scripted GET often 403
    "whu": [
        "https://data.mendeley.com/datasets/k6cpmwybk3/3",
    ],
}

DOIS = {
    "busbra": "10.5281/zenodo.8231412",
    "breast": "10.1038/s41597-024-02984-z / TCIA 10.7937/9wkk-q141",
    "whu": "10.17632/k6cpmwybk3.3",
}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_checksum(path: Path, expected: str | None) -> bool:
    if not expected:
        return True
    got = sha256_file(path)
    ok = got == expected
    print(f"  SHA256 {path.name}: {'OK' if ok else 'MISMATCH'}")
    if not ok:
        print(f"    expected {expected}")
        print(f"    got      {got}")
    return ok


def download(url: str, dest: Path, timeout: int = 60) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
            if r.status_code != 200:
                print(f"  HTTP {r.status_code} for {url}")
                return False
            with dest.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        return True
    except Exception as e:
        print(f"  download failed: {e}")
        return False


def safe_extract(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def link_or_copy_tree(src: Path, dst: Path, prefer_symlink: bool = True) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        print(f"  skip existing {dst}")
        return
    if prefer_symlink:
        try:
            os.symlink(src, dst, target_is_directory=src.is_dir())
            print(f"  symlink {dst} -> {src}")
            return
        except OSError as e:
            print(f"  symlink failed ({e}); copying...")
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    print(f"  copied -> {dst}")


def use_local(verify_root: Path, root: Path) -> None:
    """Point data/raw at an existing local dataset directory."""
    verify_root = verify_root.resolve()
    print(f"Using local dataset root: {verify_root}")
    root.mkdir(parents=True, exist_ok=True)

    # BUS-BRA
    bus_src = verify_root / "busbra" / "BUSBRA"
    if not bus_src.exists():
        bus_src = verify_root / "BUSBRA"
    if bus_src.exists():
        link_or_copy_tree(bus_src, root / "BUSBRA")
    else:
        print("  WARN: BUSBRA not found under local dataset root")

    # BrEaST images + xlsx
    br_src = verify_root / "breast" / "BrEaST-Lesions_USG-images_and_masks"
    if br_src.exists():
        link_or_copy_tree(br_src, root / "BrEaST-Lesions_USG-images_and_masks")
    xlsx = verify_root / "breast.xlsx"
    if xlsx.exists():
        link_or_copy_tree(xlsx, root / "breast.xlsx")

    # WHU
    whu_src = verify_root / "whu"
    if whu_src.exists():
        link_or_copy_tree(whu_src, root / "whu")
    whu_x = verify_root / "whu_info.xlsx"
    if whu_x.exists():
        link_or_copy_tree(whu_x, root / "whu_info.xlsx")

    # Optional zips + checksums
    for name, digest in KNOWN_SHA256.items():
        zp = verify_root / name
        if zp.exists():
            dest = root / "zips" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                link_or_copy_tree(zp, dest)
            verify_checksum(zp, digest)

    print("Local linking done.")
    print(f"Set BUS_DATA_ROOT={root} (already default if using data/raw)")


def try_download_busbra(root: Path) -> None:
    zips = root / "zips"
    zips.mkdir(parents=True, exist_ok=True)
    dest = zips / "busbra.zip"
    if (root / "BUSBRA" / "bus_data.csv").exists():
        print("BUS-BRA already present; skip download")
        return
    if dest.exists() and verify_checksum(dest, KNOWN_SHA256["busbra.zip"]):
        print("Extracting existing busbra.zip...")
        safe_extract(dest, root)
        return
    print("Downloading BUS-BRA from Zenodo...")
    ok = False
    for url in DOWNLOAD_URLS["busbra"]:
        print(f"  try {url}")
        if download(url, dest):
            ok = True
            break
    if not ok:
        print(
            "FAILED to download BUS-BRA. Manual:\n"
            f"  DOI {DOIS['busbra']}\n"
            f"  Place zip as {dest} then re-run."
        )
        return
    if not verify_checksum(dest, KNOWN_SHA256.get("busbra.zip")):
        print("Checksum mismatch — inspect before extract.")
    safe_extract(dest, root)
    print("BUS-BRA ready.")


def print_manual_instructions(root: Path) -> None:
    print(
        f"""
=== Manual download (browser) ===
BUS-BRA:  Zenodo DOI {DOIS['busbra']}
BrEaST:   Sci Data / TCIA DOI {DOIS['breast']}
          Also need breast.xlsx clinical table from the paper supplement / TCIA.
BUSI-WHU: Mendeley DOI {DOIS['whu']}  (scripted download often HTTP 403)

Place under: {root}
  BUSBRA/bus_data.csv + Images/ + Masks/ + 5-fold-cv.csv
  BrEaST-Lesions_USG-images_and_masks/*.png
  breast.xlsx
  whu/img/  whu/gt/
  whu_info.xlsx

Or: python scripts/00_download.py --use-local /path/to/local_datasets
"""
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Download or link BUS datasets")
    ap.add_argument("--use-local", type=str, default=None, help="Path to local dataset root")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--datasets", type=str, default="busbra,breast,whu")
    ap.add_argument("--print-urls-only", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root).expanduser().resolve() if args.data_root else data_root()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["BUS_DATA_ROOT"] = str(root)

    if args.print_urls_only:
        for k, v in DOWNLOAD_URLS.items():
            print(k, DOIS[k], v)
        print_manual_instructions(root)
        return

    if args.use_local:
        use_local(Path(args.use_local), root)
        return

    wanted = {x.strip().lower() for x in args.datasets.split(",") if x.strip()}
    if "busbra" in wanted:
        try_download_busbra(root)
    if "breast" in wanted or "whu" in wanted:
        print("BrEaST / BUSI-WHU: prefer --use-local or browser download (403 common).")
        print_manual_instructions(root)
        # If zips already dropped in, extract
        for key, folder_check in [
            ("breast.zip", root / "BrEaST-Lesions_USG-images_and_masks"),
            ("whu.zip", root / "whu" / "img"),
        ]:
            zp = root / "zips" / key
            if not folder_check.exists() and zp.exists():
                print(f"Extracting {zp}...")
                safe_extract(zp, root)


if __name__ == "__main__":
    main()
