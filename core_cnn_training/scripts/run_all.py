#!/usr/bin/env python3
"""Orchestrate dry-run or full pipeline."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("\n==>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(REPO))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-local", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--hw", type=str, default="configs/hw_rtx5000_ada.yaml")
    ap.add_argument("--model", type=str, default="resnet50")
    args = ap.parse_args()
    py = sys.executable

    if args.use_local:
        run([py, "scripts/00_download.py", "--use-local", args.use_local])
    run([py, "scripts/01_build_manifests.py"] + (
        ["--use-local", args.use_local] if args.use_local else []
    ))
    if not args.skip_train:
        cmd = [py, "scripts/03_train_cls.py", "--model", args.model, "--hw", args.hw, "--folds", "1"]
        if args.dry_run:
            cmd.append("--dry-run")
        else:
            cmd = [py, "scripts/03_train_cls.py", "--model", args.model, "--hw", args.hw]
        run(cmd)
        if not args.dry_run:
            run([py, "scripts/04_eval_external.py", "--model", args.model])
            run([py, "scripts/06_birads_compare.py", "--model", args.model, "--external", "breast"])
    print("Done. See outputs/ and data/manifests/leakage_report.md")


if __name__ == "__main__":
    main()
