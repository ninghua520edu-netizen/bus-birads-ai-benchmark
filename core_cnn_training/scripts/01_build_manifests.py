#!/usr/bin/env python3
"""Build patient-level manifests and leakage report from raw BUS datasets.

Never modifies raw files. Writes:
  data/manifests/busbra_images.csv
  data/manifests/busbra_folds.csv
  data/manifests/breast_external.csv
  data/manifests/whu_external.csv
  data/manifests/whu_patient_split.csv
  data/manifests/leakage_report.md
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.paths import (  # noqa: E402
    breast_root,
    breast_xlsx,
    busbra_root,
    data_root,
    manifests_dir,
    whu_root,
    whu_xlsx,
)
from src.seed import SEED, set_seed  # noqa: E402
from src.splits import assert_no_patient_leakage, busbra_fold_masks, whu_patient_split  # noqa: E402


def _link_local(verify: Path, root: Path) -> None:
    """Ensure data_root points at usable layout (symlink)."""
    import os as _os
    import shutil

    def link(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            return
        try:
            _os.symlink(src, dst, target_is_directory=src.is_dir())
        except OSError:
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)

    bus = verify / "busbra" / "BUSBRA"
    if bus.exists():
        link(bus, root / "BUSBRA")
    br = verify / "breast" / "BrEaST-Lesions_USG-images_and_masks"
    if br.exists():
        link(br, root / "BrEaST-Lesions_USG-images_and_masks")
    if (verify / "breast.xlsx").exists():
        link(verify / "breast.xlsx", root / "breast.xlsx")
    if (verify / "whu").exists():
        link(verify / "whu", root / "whu")
    if (verify / "whu_info.xlsx").exists():
        link(verify / "whu_info.xlsx", root / "whu_info.xlsx")


def build_busbra(root: Path):
    notes: list[str] = []
    broot = busbra_root(root)
    meta = pd.read_csv(broot / "bus_data.csv")
    folds = pd.read_csv(broot / "5-fold-cv.csv")
    assert len(meta) == len(folds), f"bus_data {len(meta)} vs folds {len(folds)}"
    assert set(meta["ID"]) == set(folds["ID"]), "ID mismatch bus_data vs 5-fold-cv"

    rows = []
    missing_img = missing_mask = 0
    for _, r in meta.iterrows():
        img_p = broot / "Images" / f"{r['ID']}.png"
        # Official naming: Images/bus_XXXX-l.png ↔ Masks/mask_XXXX-l.png
        mask_id = str(r["ID"]).replace("bus_", "mask_", 1)
        msk_p = broot / "Masks" / f"{mask_id}.png"
        if not img_p.exists():
            alt = list((broot / "Images").glob(f"{r['ID']}.*"))
            img_p = alt[0] if alt else img_p
            if not img_p.exists():
                missing_img += 1
        if not msk_p.exists():
            alt = list((broot / "Masks").glob(f"{mask_id}.*"))
            if not alt:
                alt = list((broot / "Masks").glob(f"*{str(r['ID']).replace('bus_', '')}.*"))
            msk_p = alt[0] if alt else msk_p
            if not msk_p.exists():
                missing_mask += 1
        label = 1 if str(r["Pathology"]).lower() == "malignant" else 0
        rows.append(
            {
                "dataset": "BUS-BRA",
                "image_id": r["ID"],
                "patient_id": str(r["Case"]),
                "label": label,
                "pathology": r["Pathology"],
                "histology": r.get("Histology", ""),
                "birads": r["BIRADS"],
                "device": r.get("Device", ""),
                "side": r.get("Side", ""),
                "bbox": r.get("BBOX", ""),
                "width": r.get("Width", ""),
                "height": r.get("Height", ""),
                "image_path": str(img_p.resolve()) if img_p.exists() else "",
                "mask_path": str(msk_p.resolve()) if msk_p.exists() else "",
            }
        )
    images = pd.DataFrame(rows)
    if missing_img or missing_mask:
        notes.append(f"BUS-BRA missing files: img={missing_img} mask={missing_mask}")

    # Merge fold columns
    fold_out = folds.merge(meta[["ID", "Case"]], on="ID", how="left")
    fold_out = fold_out.rename(columns={"ID": "image_id", "Case": "patient_id"})
    fold_out["patient_id"] = fold_out["patient_id"].astype(str)

    # Leakage checks per official semantics
    errors: list[str] = []
    fold_summary = []
    for k in range(1, 6):
        masks = busbra_fold_masks(fold_out, k, mode="official", case_col="patient_id")
        # Test vs train+valid must be patient-disjoint
        tv = masks["train"] | masks["valid"]
        errors += assert_no_patient_leakage(
            fold_out, masks["test"], tv, "patient_id", label=f"fold{k} test-vs-rest"
        )
        # Document train∩valid patient overlap (official quirk)
        tr_c = set(fold_out.loc[masks["train"], "patient_id"])
        va_c = set(fold_out.loc[masks["valid"], "patient_id"])
        overlap = tr_c & va_c
        fold_summary.append(
            {
                "fold": k,
                "n_test_img": int(masks["test"].sum()),
                "n_train_img": int(masks["train"].sum()),
                "n_valid_img": int(masks["valid"].sum()),
                "n_test_pat": len(set(fold_out.loc[masks["test"], "patient_id"])),
                "n_train_pat": len(tr_c),
                "n_valid_pat": len(va_c),
                "train_valid_patient_overlap": len(overlap),
            }
        )
        # patient_safe_val mode should eliminate overlap
        masks2 = busbra_fold_masks(fold_out, k, mode="patient_safe_val", case_col="patient_id")
        tr2 = set(fold_out.loc[masks2["train"], "patient_id"])
        va2 = set(fold_out.loc[masks2["valid"], "patient_id"])
        if tr2 & va2:
            errors.append(f"fold{k} patient_safe_val still overlaps")

    notes.append(
        "Official BUS-BRA: test is patient-disjoint from train+valid; "
        "train∩valid may share Cases via L/R views (see fold table). "
        "Use split_mode=patient_safe_val to remove valid rows of overlapping Cases."
    )
    notes.append(f"BUS-BRA images={len(images)} patients={images['patient_id'].nunique()}")
    notes.append(f"Pathology: {images['pathology'].value_counts().to_dict()}")
    notes.append(f"BIRADS: {images['birads'].value_counts().to_dict()}")
    notes.append("No age in BUS-BRA clinical table.")
    return images, fold_out, notes, fold_summary, errors


def build_breast(root: Path) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    broot = breast_root(root)
    xlsx = breast_xlsx(root)
    meta = pd.read_excel(xlsx)
    # Exclude normal (no tumor) from binary malignant/benign external test
    cls = meta["Classification"].astype(str).str.lower()
    binary = meta[cls.isin(["benign", "malignant"])].copy()
    normals = int((cls == "normal").sum())
    notes.append(
        f"BrEaST rows={len(meta)} binary={len(binary)} normal_excluded={normals}; "
        f"Verification biopsy={(meta['Verification']=='confirmed by biopsy').sum()} "
        f"FU={(meta['Verification']=='confirmed by follow-up care').sum()}"
    )
    rows = []
    miss = 0
    for _, r in binary.iterrows():
        img_p = broot / str(r["Image_filename"])
        mname = r["Mask_tumor_filename"]
        msk_p = broot / str(mname) if pd.notna(mname) else None
        if not img_p.exists():
            miss += 1
        label = 1 if str(r["Classification"]).lower() == "malignant" else 0
        rows.append(
            {
                "dataset": "BrEaST",
                "image_id": str(r["Image_filename"]),
                "patient_id": str(r["CaseID"]),
                "label": label,
                "classification": r["Classification"],
                "birads": r["BIRADS"],
                "verification": r["Verification"],
                "diagnosis": r.get("Diagnosis", ""),
                "age": r.get("Age", ""),
                "shape": r.get("Shape", ""),
                "margin": r.get("Margin", ""),
                "image_path": str(img_p.resolve()) if img_p.exists() else "",
                "mask_path": str(msk_p.resolve()) if msk_p and msk_p.exists() else "",
                "bbox": "",
            }
        )
    df = pd.DataFrame(rows)
    if miss:
        notes.append(f"BrEaST missing images: {miss}")
    # One image per CaseID typically
    if df["patient_id"].duplicated().any():
        notes.append("BrEaST: some CaseID have multiple rows — treat CaseID as patient.")
    notes.append(f"BrEaST external usable: n={len(df)} mal={int(df['label'].sum())} ben={int((df['label']==0).sum())}")
    return df, notes


def build_whu(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    notes: list[str] = []
    wroot = whu_root(root)
    xlsx = whu_xlsx(root)
    meta = pd.read_excel(xlsx)
    label_col = "Benign(0)\nmalignant(1)"
    if label_col not in meta.columns:
        # fallback fuzzy
        cands = [c for c in meta.columns if "malignant" in str(c).lower() or "Benign" in str(c)]
        if not cands:
            raise KeyError(f"Cannot find label column in {list(meta.columns)}")
        label_col = cands[0]
        notes.append(f"WHU using label column {label_col!r}")

    rows = []
    miss = 0
    for _, r in meta.iterrows():
        name = str(r["img_names"])
        img_p = wroot / "img" / name
        gt_p = wroot / "gt" / name
        if not img_p.exists():
            miss += 1
        label = int(r[label_col])
        rows.append(
            {
                "dataset": "BUSI-WHU",
                "image_id": name,
                "patient_id": str(r["patient_index"]),
                "label": label,
                "birads": "",  # not provided
                "image_path": str(img_p.resolve()) if img_p.exists() else "",
                "mask_path": str(gt_p.resolve()) if gt_p.exists() else "",
                "bbox": "",
                "scale_px_cm": r.get("scale(pixel/cm)", ""),
            }
        )
    df = pd.DataFrame(rows)
    if miss:
        notes.append(f"WHU missing images: {miss}")
    n_pat = df["patient_id"].nunique()
    notes.append(
        f"WHU images={len(df)} patients={n_pat} mal_img={int(df['label'].sum())} "
        f"ben_img={int((df['label']==0).sum())}; multi-image patients="
        f"{int((df.groupby('patient_id').size()>1).sum())}"
    )
    notes.append(
        "HuggingFace BUSI-WHU mirrors may leak patients across splits — "
        "we IGNORE HF splits and rebuild patient-level splits here. "
        "For the paper, ALL WHU is external test (no training)."
    )

    # Optional internal split (not used as paper train)
    # Patient-level label
    pat_lab = df.groupby("patient_id")["label"].agg(lambda s: int(s.mode().iloc[0]))
    split = whu_patient_split(pat_lab.index.to_numpy(), pat_lab.to_numpy(), seed=SEED)
    # Assert no patient in two splits
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        sa = set(split.loc[split["split"] == a, "patient_id"].astype(str))
        sb = set(split.loc[split["split"] == b, "patient_id"].astype(str))
        if sa & sb:
            notes.append(f"ERROR WHU split leak {a}-{b}")
    return df, split, notes


def write_leakage_report(
    path: Path,
    bus_notes: list[str],
    fold_summary: list[dict],
    breast_notes: list[str],
    whu_notes: list[str],
    hard_errors: list[str],
    counts: dict,
) -> None:
    lines = [
        "# Leakage & manifest report",
        "",
        f"Seed: {SEED}",
        "",
        "## Counts",
        "",
        "```",
        *[f"{k}: {v}" for k, v in counts.items()],
        "```",
        "",
        "## BUS-BRA official 5-fold summary",
        "",
        "| fold | test_img | train_img | valid_img | test_pat | train_pat | valid_pat | train∩valid_pat |",
        "|-----:|---------:|----------:|----------:|---------:|----------:|----------:|----------------:|",
    ]
    for s in fold_summary:
        lines.append(
            f"| {s['fold']} | {s['n_test_img']} | {s['n_train_img']} | {s['n_valid_img']} | "
            f"{s['n_test_pat']} | {s['n_train_pat']} | {s['n_valid_pat']} | {s['train_valid_patient_overlap']} |"
        )
    lines += ["", "## BUS-BRA notes", ""]
    for n in bus_notes:
        lines.append(f"- {n}")
    lines += ["", "## BrEaST notes", ""]
    for n in breast_notes:
        lines.append(f"- {n}")
    lines += ["", "## BUSI-WHU notes", ""]
    for n in whu_notes:
        lines.append(f"- {n}")
    lines += ["", "## Hard assertions (test↔train patient leakage)", ""]
    if hard_errors:
        lines.append("**FAILED:**")
        for e in hard_errors:
            lines.append(f"- {e}")
    else:
        lines.append("All official fold test sets are patient-disjoint from train+valid.")
    lines += [
        "",
        "## Policy for the paper",
        "",
        "- Train / tune / calibrate **only** on BUS-BRA.",
        "- BrEaST = primary external test; BUSI-WHU = secondary external test (all patients).",
        "- Prefer `split_mode=patient_safe_val` when reporting validation metrics.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-local", type=str, default=None, help="verify/ root to symlink")
    ap.add_argument("--data-root", type=str, default=None)
    args = ap.parse_args()
    set_seed(SEED)

    root = Path(args.data_root).expanduser().resolve() if args.data_root else data_root()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["BUS_DATA_ROOT"] = str(root)

    if args.use_local:
        _link_local(Path(args.use_local).resolve(), root)

    out = manifests_dir()
    bus_images, bus_folds, bus_notes, fold_summary, hard_errors = build_busbra(root)
    breast_df, breast_notes = build_breast(root)
    whu_df, whu_split, whu_notes = build_whu(root)

    bus_images.to_csv(out / "busbra_images.csv", index=False)
    bus_folds.to_csv(out / "busbra_folds.csv", index=False)
    breast_df.to_csv(out / "breast_external.csv", index=False)
    whu_df.to_csv(out / "whu_external.csv", index=False)
    whu_split.to_csv(out / "whu_patient_split.csv", index=False)

    counts = {
        "BUS-BRA images": len(bus_images),
        "BUS-BRA patients": int(bus_images["patient_id"].nunique()),
        "BUS-BRA malignant images": int(bus_images["label"].sum()),
        "BUS-BRA benign images": int((bus_images["label"] == 0).sum()),
        "BrEaST external images": len(breast_df),
        "BrEaST patients": int(breast_df["patient_id"].nunique()),
        "BrEaST malignant": int(breast_df["label"].sum()),
        "WHU images": len(whu_df),
        "WHU patients": int(whu_df["patient_id"].nunique()),
        "WHU malignant images": int(whu_df["label"].sum()),
    }
    write_leakage_report(
        out / "leakage_report.md",
        bus_notes,
        fold_summary,
        breast_notes,
        whu_notes,
        hard_errors,
        counts,
    )
    print(f"Wrote manifests to {out}")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    if hard_errors:
        print("HARD ERRORS:")
        for e in hard_errors:
            print(" ", e)
        sys.exit(1)
    print("Leakage assertions PASSED (test patient-disjoint).")


if __name__ == "__main__":
    # Fix: build_busbra currently annotated wrong — rewrite clean return
    main()
