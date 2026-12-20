#!/usr/bin/env python3
"""Optional cache of resized / ROI / background-only tensors under data/cache/.

Raw files are NEVER overwritten. Caching is optional — Datasets can also
crop on the fly via input_mode.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.paths import cache_dir, manifests_dir  # noqa: E402
from src.seed import SEED, set_seed  # noqa: E402
from src.transforms import apply_input_mode  # noqa: E402


def _parse_bbox(val):
    import ast

    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, str) and val.strip():
        try:
            return [int(x) for x in ast.literal_eval(val)]
        except Exception:
            return None
    return None


def process_manifest(csv_path: Path, modes: list[str], img_size: int, out_root: Path) -> None:
    df = pd.read_csv(csv_path)
    for mode in modes:
        dest = out_root / mode / csv_path.stem
        dest.mkdir(parents=True, exist_ok=True)
        meta_rows = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{csv_path.stem}:{mode}"):
            ip = Path(row["image_path"])
            if not ip.exists():
                continue
            img = np.asarray(Image.open(ip).convert("RGB"))
            mp = row.get("mask_path", "")
            mask = None
            if isinstance(mp, str) and mp and Path(mp).exists():
                m = np.asarray(Image.open(mp))
                if m.ndim == 3:
                    m = m[..., 0]
                mask = (m > 0).astype(np.uint8)
            bbox = _parse_bbox(row.get("bbox", None))
            try:
                out = apply_input_mode(img, mask, mode, bbox=bbox)
            except ValueError:
                out = img
            # resize longest side + pad square
            pil = Image.fromarray(out)
            pil.thumbnail((img_size, img_size), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (img_size, img_size), (0, 0, 0))
            canvas.paste(pil, ((img_size - pil.size[0]) // 2, (img_size - pil.size[1]) // 2))
            out_name = f"{row['image_id']}.png".replace("/", "_")
            out_path = dest / out_name
            canvas.save(out_path)
            meta_rows.append({**row.to_dict(), "cached_path": str(out_path)})
        pd.DataFrame(meta_rows).to_csv(dest / "manifest.csv", index=False)
        (dest / "meta.json").write_text(
            json.dumps({"mode": mode, "img_size": img_size, "seed": SEED, "n": len(meta_rows)}, indent=2),
            encoding="utf-8",
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=str, default="whole,gt_roi,bbox_roi,background")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--datasets", type=str, default="busbra,breast,whu")
    ap.add_argument("--dry-run", action="store_true", help="Process only first 8 rows per CSV")
    args = ap.parse_args()
    set_seed(SEED)
    man = manifests_dir()
    mapping = {
        "busbra": man / "busbra_images.csv",
        "breast": man / "breast_external.csv",
        "whu": man / "whu_external.csv",
    }
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out = cache_dir()
    for key in [k.strip() for k in args.datasets.split(",")]:
        csv_path = mapping[key]
        if not csv_path.exists():
            raise FileNotFoundError(f"Run 01_build_manifests.py first: missing {csv_path}")
        if args.dry_run:
            df = pd.read_csv(csv_path).head(8)
            tmp = out / "_dry" / csv_path.name
            tmp.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(tmp, index=False)
            process_manifest(tmp, modes, args.img_size, out)
        else:
            process_manifest(csv_path, modes, args.img_size, out)
    print(f"Cache under {out}")


if __name__ == "__main__":
    main()
