#!/usr/bin/env python3
"""Stage 1.5-6: Pure-Public 3-Cohort (BUS-BRA + BrEaST + BUSI-WHU; n=2,132; ZERO)
Padding-Free Whole-Image & Tight-ROI Dataset-ID Linear Probing (Forward-Only, Zero Retraining).

Features per-encoder JSON checkpointing (`outputs_s15/dataset_id_cache/`) and exact OOS
image-index slicing (mathematically identical to full extraction while ~2.5x faster).
Merges 17 forward-probed encoders with 7 Stage 1 P0-1/2/3 summaries -> 24-encoder table.
"""
from __future__ import annotations
import os

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models as tvm

SUPP_ROOT = Path(os.environ.get("BUS_SUPP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(SUPP_ROOT))

from common_p0_p2 import (  # noqa: E402
    PROJECT,
    READY_DIR,
    SEED,
    SUPP_OUT,
    USFM_CKPT,
    USFMAE_CKPT,
    V1_OUT,
    V2_OUT,
    FlexImageDataset,
    USFMAELoRAClassifier,
    USFMLoRAClassifier,
    build_pil_tf,
    get_device,
    load_pure_public_manifest,
    load_usfm_encoder,
    load_usfmae_encoder,
    run_dataset_id_probe,
)

sys.path.insert(0, str(PROJECT / "analysis/code_release_v1"))
from src.models import ClassifierWrapper, build_classifier  # noqa: E402

OUT_S15 = SUPP_ROOT / "outputs_s15"
CACHE_DIR = OUT_S15 / "dataset_id_cache"


def free_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        torch.mps.empty_cache()


def make_v2_resnet50() -> nn.Module:
    return ClassifierWrapper(build_classifier("resnet50", num_classes=1, pretrained=False), num_classes=1)


def make_v2_effnet() -> nn.Module:
    m = tvm.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m


def _load_sd(path: Path) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        return sd["state_dict"]
    return sd


def _extract_indexed_feats(
    model: nn.Module,
    kind: str,
    x_all: torch.Tensor,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    chunks = []
    idx_list = indices.tolist()
    with torch.no_grad():
        for start in range(0, len(idx_list), batch_size):
            batch_idx = idx_list[start : start + batch_size]
            x = x_all[batch_idx].to(device)
            if kind == "timm_resnet50":
                inner = model.backbone
                f = inner.forward_head(inner.forward_features(x), pre_logits=True)
            elif kind == "tv_resnet50":
                x1 = model.maxpool(model.relu(model.bn1(model.conv1(x))))
                x4 = model.layer4(model.layer3(model.layer2(model.layer1(x1))))
                f = torch.flatten(model.avgpool(x4), 1)
            elif kind == "tv_effnet":
                f = torch.flatten(model.avgpool(model.features(x)), 1)
            elif kind == "fm_lora":
                f = model.backbone(x)
            elif kind == "fm_frozen":
                f = model(x)
            else:
                raise ValueError(kind)
            if f.ndim > 2:
                f = torch.flatten(f, 1)
            assert f.ndim == 2 and f.shape[1] in (768, 1280, 2048), f"Unexpected shape {tuple(f.shape)} for {kind}"
            chunks.append(f.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def _aggregate_patient_feats(img_feats: np.ndarray, man_df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    meta = man_df[["cohort", "patient_id", "label"]].copy().reset_index(drop=True)
    assert not (meta["cohort"].astype(str) == "").any()
    meta["ukey"] = meta["cohort"].astype(str) + "::" + meta["patient_id"].astype(str)
    pat_rows = []
    pat_feats = []
    for ukey, grp in meta.groupby("ukey", sort=True):
        idxs = grp.index.to_numpy()
        pat_feats.append(img_feats[idxs].mean(axis=0))
        pat_rows.append({
            "ukey": ukey,
            "cohort": str(grp["cohort"].iloc[0]),
            "patient_id": str(grp["patient_id"].iloc[0]),
            "label": int(grp["label"].iloc[0]),
        })
    return np.asarray(pat_feats, dtype=np.float64), pd.DataFrame(pat_rows)


def _materialize_mode_tensor(man_pure: pd.DataFrame, stretch_tf, mode: str) -> torch.Tensor:
    loader = DataLoader(FlexImageDataset(man_pure, stretch_tf, mode=mode, is_pil=True), batch_size=64, shuffle=False, num_workers=0)
    return torch.cat([b["image"] for b in loader], dim=0)


def _probe_all_17_for_mode(
    mode_name: str,
    cf_mode: str,
    man_pure: pd.DataFrame,
    stretch_tf,
    splits_busbra: pd.DataFrame,
    ms_splits: dict[str, pd.DataFrame],
    device: torch.device,
) -> dict[str, dict]:
    t0 = time.time()
    n_img = len(man_pure)
    man_iids = man_pure["image_id"].astype(str).to_numpy()
    man_cohs = man_pure["cohort"].astype(str).to_numpy()
    man_pids = man_pure["patient_id"].astype(str).to_numpy()
    non_busbra_mask = man_cohs != "BUS-BRA"

    # Precompute OOS fold indices for S0 models
    s0_fold_indices: list[np.ndarray] = []
    for k in range(1, 6):
        sp_k = splits_busbra[splits_busbra["fold"] == k]
        te_ids = set(sp_k[sp_k["split"] == "test"]["image_id"].astype(str))
        te_pids = set(man_pure.loc[man_pure["image_id"].astype(str).isin(te_ids), "patient_id"].astype(str))
        is_busbra_te_k = (man_cohs == "BUS-BRA") & np.isin(man_pids, list(te_pids))
        s0_fold_indices.append(np.where(non_busbra_mask | is_busbra_te_k)[0])

    # Precompute OOS fold indices for multi-source arms
    ms_fold_indices: dict[str, list[np.ndarray]] = {}
    for arm, sp_df in ms_splits.items():
        lst = []
        for k in range(1, 6):
            sp_k = sp_df[sp_df["fold"] == k]
            tr_va_ids = set(sp_k[sp_k["split"].isin(["train", "valid"])]["image_id"].astype(str))
            lst.append(np.where([iid not in tr_va_ids for iid in man_iids])[0])
        ms_fold_indices[arm] = lst

    keys_all = [
        "imagenet_resnet50_pretrained", "imagenet_effnetb0_pretrained",
        "resnet50_frozen", "effnetb0_frozen", "ms_effnet_A1", "ms_effnet_A2", "ms_effnet_B",
        "usfm_lp", "usfm_lora", "ms_usfm_lora_A1", "ms_usfm_lora_A2", "ms_usfm_lora_B",
        "usfmae_lp", "usfmae_lora", "ms_usfmae_lora_A1", "ms_usfmae_lora_A2", "ms_usfmae_lora_B",
    ]

    def _cache_path(key: str) -> Path:
        return CACHE_DIR / f"{mode_name}__{key}.json"

    def _save_key(key: str, res: dict) -> dict:
        _cache_path(key).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    out: dict[str, dict] = {}
    missing: set[str] = set()
    for key in keys_all:
        cp = _cache_path(key)
        if cp.is_file():
            out[key] = json.loads(cp.read_text(encoding="utf-8"))
        else:
            missing.add(key)

    if not missing:
        print(f"[S1.5-6] All 17 encoders already cached for mode={mode_name}; skipping tensor extraction.", flush=True)
        return out

    print(f"[S1.5-6] Materializing tensor for mode={mode_name} ({len(missing)} remaining encoders)...", flush=True)
    x_all = _materialize_mode_tensor(man_pure, stretch_tf, cf_mode)
    all_indices = np.arange(n_img)

    def _eval_s0_indexed(model_builder, kind: str, ckpt_fn, key: str) -> None:
        if key not in missing:
            return
        model = model_builder().to(device)
        sum_feats: np.ndarray | None = None
        counts = np.zeros(n_img, dtype=np.float32)
        for k in range(1, 6):
            ckpt_p = ckpt_fn(k)
            if kind == "fm_lora":
                saved = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                model.load_trainable_state_dict(saved["trainable_state_dict"])
            else:
                model.load_state_dict(_load_sd(ckpt_p), strict=True)
            idx_k = s0_fold_indices[k - 1]
            fk = _extract_indexed_feats(model, kind, x_all, idx_k, device)
            if sum_feats is None:
                sum_feats = np.zeros((n_img, fk.shape[1]), dtype=np.float32)
            sum_feats[idx_k] += fk
            counts[idx_k] += 1.0
        assert sum_feats is not None and (counts >= 1.0).all()
        oof_img = sum_feats / counts[:, None]
        pf, pdf = _aggregate_patient_feats(oof_img, man_pure)
        res = run_dataset_id_probe(pf, pdf)
        res["eval_scope"] = "3cohort_OOF_plus_external"
        out[key] = _save_key(key, res)
        del model
        free_mps()
        print(f"  [{mode_name}] {key:32s} -> DID={res['dataset_id_macro_auroc']:.4f}", flush=True)

    def _eval_ms_indexed(model_builder, kind: str, arm: str, ckpt_fn, key: str) -> None:
        if key not in missing:
            return
        model = model_builder().to(device)
        fold_res = []
        for k in range(1, 6):
            ckpt_p = ckpt_fn(arm, k)
            if kind == "fm_lora":
                saved = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                model.load_trainable_state_dict(saved["trainable_state_dict"])
            else:
                model.load_state_dict(_load_sd(ckpt_p), strict=True)
            idx_k = ms_fold_indices[arm][k - 1]
            fk = _extract_indexed_feats(model, kind, x_all, idx_k, device)
            sub_df = man_pure.iloc[idx_k].reset_index(drop=True)
            pf_k, pdf_k = _aggregate_patient_feats(fk, sub_df)
            fold_res.append(run_dataset_id_probe(pf_k, pdf_k))
        res = {
            "n_patients": int(round(np.mean([r["n_patients"] for r in fold_res]))),
            "cohorts": fold_res[0]["cohorts"],
            "dataset_id_macro_auroc": float(np.mean([r["dataset_id_macro_auroc"] for r in fold_res])),
            "dataset_id_macro_auroc_sd": float(np.std([r["dataset_id_macro_auroc"] for r in fold_res], ddof=1)),
            "dataset_id_accuracy": float(np.mean([r["dataset_id_accuracy"] for r in fold_res])),
            "pooled_malignancy_auroc": float(np.mean([r["pooled_malignancy_auroc"] for r in fold_res])),
            "mean_within_cohort_malignancy_auroc": float(np.mean([r["mean_within_cohort_malignancy_auroc"] for r in fold_res])),
            "eval_scope": "5fold_strict_OOS_pure_public_3cohort",
            "per_fold": fold_res,
        }
        out[key] = _save_key(key, res)
        del model
        free_mps()
        print(f"  [{mode_name}] {key:32s} -> DID={res['dataset_id_macro_auroc']:.4f}", flush=True)

    # 1. Frozen pretrained (4)
    for key, builder, kind in [
        ("imagenet_resnet50_pretrained", lambda: tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1), "tv_resnet50"),
        ("imagenet_effnetb0_pretrained", lambda: tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1), "tv_effnet"),
        ("usfm_lp", lambda: load_usfm_encoder(USFM_CKPT, device="cpu"), "fm_frozen"),
        ("usfmae_lp", lambda: load_usfmae_encoder(USFMAE_CKPT, device="cpu"), "fm_frozen"),
    ]:
        if key not in missing:
            continue
        enc = builder().to(device).eval()
        f = _extract_indexed_feats(enc, kind, x_all, all_indices, device)
        pf, pdf = _aggregate_patient_feats(f, man_pure)
        res = run_dataset_id_probe(pf, pdf)
        res["eval_scope"] = "frozen_all_3cohort"
        out[key] = _save_key(key, res)
        del enc, f
        free_mps()
        print(f"  [{mode_name}] {key:32s} -> DID={res['dataset_id_macro_auroc']:.4f} | WithinMal={res['mean_within_cohort_malignancy_auroc']:.4f}", flush=True)

    # 2. CNN S0 & MultiSrc
    _eval_s0_indexed(make_v2_resnet50, "timm_resnet50", lambda k: READY_DIR / f"b3_resnet50/fold{k}/model.pt", "resnet50_frozen")
    _eval_s0_indexed(make_v2_effnet, "tv_effnet", lambda k: V1_OUT / f"checkpoints/effnet_b0_b3/fold{k}/model.pt", "effnetb0_frozen")
    for arm in ("A1", "A2", "B"):
        _eval_ms_indexed(make_v2_effnet, "tv_effnet", arm, lambda a, k: V2_OUT / f"multisource/checkpoints/effnet_{a}/fold{k}/state.pt", f"ms_effnet_{arm}")

    # 3. USFM-LoRA S0 & MultiSrc (construct backbone per family)
    usfm_builder = lambda: USFMLoRAClassifier(USFM_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    _eval_s0_indexed(usfm_builder, "fm_lora", lambda k: V1_OUT / f"checkpoints/usfm_lora/fold{k}/lora_state.pt", "usfm_lora")
    for arm in ("A1", "A2", "B"):
        _eval_ms_indexed(usfm_builder, "fm_lora", arm, lambda a, k: V2_OUT / f"multisource/checkpoints/usfm_lora_{a}/fold{k}/state.pt", f"ms_usfm_lora_{arm}")

    # 4. USF-MAE-LoRA S0 & MultiSrc
    mae_builder = lambda: USFMAELoRAClassifier(USFMAE_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    _eval_s0_indexed(mae_builder, "fm_lora", lambda k: V2_OUT / f"checkpoints/usfmae_lora/fold{k}/lora_state.pt", "usfmae_lora")
    for arm in ("A1", "A2", "B"):
        _eval_ms_indexed(mae_builder, "fm_lora", arm, lambda a, k: V2_OUT / f"multisource/checkpoints/usfmae_lora_{a}/fold{k}/state.pt", f"ms_usfmae_lora_{arm}")

    del x_all
    free_mps()
    print(f"[S1.5-6] Finished all 17 encoders for mode={mode_name} in {time.time()-t0:.1f}s", flush=True)
    return out


def main() -> int:
    t0 = time.time()
    OUT_S15.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    man_pure = load_pure_public_manifest()
    assert sorted(man_pure["cohort"].unique().tolist()) == ["BUS-BRA", "BUSI-WHU", "BrEaST"]
    splits_busbra = pd.read_csv(V1_OUT / "predictions/busbra_patient_safe_splits.csv")
    ms_splits = {
        "A1": pd.read_csv(V2_OUT / f"multisource/splits_arm_A1_seed{SEED}.csv"),
        "A2": pd.read_csv(V2_OUT / "multisource/splits_arm_A2.csv"),
        "B": pd.read_csv(V2_OUT / "multisource/splits_arm_B.csv"),
    }
    stretch_tf = build_pil_tf(224, mode="stretch", train=False)

    res_whole = _probe_all_17_for_mode("whole3c", "whole", man_pure, stretch_tf, splits_busbra, ms_splits, device)
    res_roi = _probe_all_17_for_mode("roi3c", "roi_tight", man_pure, stretch_tf, splits_busbra, ms_splits, device)

    meta_17 = [
        ("imagenet_resnet50_pretrained", "ImageNet-ResNet50 (Pretrained)", "frozen_pretrained"),
        ("imagenet_effnetb0_pretrained", "ImageNet-EffNetB0 (Pretrained)", "frozen_pretrained"),
        ("usfm_lp", "USFM (Frozen Pretrained / LP)", "v2_primary_6"),
        ("usfmae_lp", "USF-MAE (Frozen Pretrained / LP)", "v2_primary_6"),
        ("resnet50_frozen", "ResNet-50 (S0)", "v2_primary_6"),
        ("effnetb0_frozen", "EfficientNet-B0 (S0)", "v2_primary_6"),
        ("usfm_lora", "USFM-LoRA (S0)", "v2_primary_6"),
        ("usfmae_lora", "USF-MAE-LoRA (S0)", "v2_primary_6"),
        ("ms_effnet_A1", "MultiSrc EffNet-A1", "v2_multisource"),
        ("ms_effnet_A2", "MultiSrc EffNet-A2", "v2_multisource"),
        ("ms_effnet_B", "MultiSrc EffNet-B", "v2_multisource"),
        ("ms_usfm_lora_A1", "MultiSrc USFM-LoRA-A1", "v2_multisource"),
        ("ms_usfm_lora_A2", "MultiSrc USFM-LoRA-A2", "v2_multisource"),
        ("ms_usfm_lora_B", "MultiSrc USFM-LoRA-B", "v2_multisource"),
        ("ms_usfmae_lora_A1", "MultiSrc USF-MAE-LoRA-A1", "v2_multisource"),
        ("ms_usfmae_lora_A2", "MultiSrc USF-MAE-LoRA-A2", "v2_multisource"),
        ("ms_usfmae_lora_B", "MultiSrc USF-MAE-LoRA-B", "v2_multisource"),
    ]

    rows = []
    payload = {}
    for mk, ml, grp in meta_17:
        rw = res_whole[mk]
        rr = res_roi[mk]
        rows.append({
            "model_key": mk,
            "model_label": ml,
            "group": grp,
            "cohorts": "BUS-BRA+BrEaST+BUSI-WHU",
            "n_patients": rw["n_patients"],
            "whole_dataset_id_macro_auroc": rw["dataset_id_macro_auroc"],
            "whole_dataset_id_acc": rw["dataset_id_accuracy"],
            "whole_pooled_mal_auroc": rw["pooled_malignancy_auroc"],
            "whole_mean_within_mal_auroc": rw["mean_within_cohort_malignancy_auroc"],
            "roi_dataset_id_macro_auroc": rr["dataset_id_macro_auroc"],
            "roi_dataset_id_acc": rr["dataset_id_accuracy"],
            "roi_pooled_mal_auroc": rr["pooled_malignancy_auroc"],
            "roi_mean_within_mal_auroc": rr["mean_within_cohort_malignancy_auroc"],
            "source": "s15_recomputed_forward",
        })
        payload[mk] = {"model_label": ml, "group": grp, "whole3c": rw, "roi3c": rr}

    # Merge Stage 1 P0-1, P0-2, P0-3 pure-public 3-cohort Dataset-ID results
    p01 = json.loads((SUPP_OUT / "p0_1_imagenet_vit/p0_1_imagenet_vit_summary.json").read_text(encoding="utf-8"))
    p02 = json.loads((SUPP_OUT / "p0_2_preprocessing_matched/p0_2_preprocessing_matched_summary.json").read_text(encoding="utf-8"))
    p03 = json.loads((SUPP_OUT / "p0_3_roi_and_highres384/p0_3_roi_and_highres384_summary.json").read_text(encoding="utf-8"))

    p0_specs = [
        ("imagenet_vit_lp", "ImageNet-ViT-LP (P0-1)", "p0_1_controls", p01["ImageNet_ViT_LP"]),
        ("imagenet_vit_lora", "ImageNet-ViT-LoRA (P0-1)", "p0_1_controls", p01["ImageNet_ViT_LoRA"]),
        ("effnetb0_direct_stretch", "EffNetB0-DirectStretch (P0-2)", "p0_2_controls", p02["EffNetB0_DirectStretch_224"]),
        ("usfm_lora_letterbox", "USFM-LoRA-Letterbox (P0-2)", "p0_2_controls", p02["USFM_LoRA_Letterbox_224"]),
        ("effnetb0_whole_384", "EffNetB0-Whole384 (P0-3)", "p0_3_controls", p03["EffNetB0_Whole_384"]),
        ("effnetb0_bbox_roi20_224", "EffNetB0-BBoxROI20 (P0-3)", "p0_3_controls", p03["EffNetB0_BBoxROI20_224"]),
        ("usfm_lora_bbox_roi20_224", "USFM-LoRA-BBoxROI20 (P0-3)", "p0_3_controls", p03["USFM_LoRA_BBoxROI20_224"]),
    ]
    for mk, ml, grp, src in p0_specs:
        rw = src.get("dataset_id_padfree_whole3c")
        rr = src["dataset_id_padfree_roi3c"]
        rows.append({
            "model_key": mk,
            "model_label": ml,
            "group": grp,
            "cohorts": "BUS-BRA+BrEaST+BUSI-WHU",
            "n_patients": rr["n_patients"],
            "whole_dataset_id_macro_auroc": float(rw["dataset_id_macro_auroc"]) if rw else np.nan,
            "whole_dataset_id_acc": float(rw["dataset_id_accuracy"]) if rw else np.nan,
            "whole_pooled_mal_auroc": float(rw["pooled_malignancy_auroc"]) if rw else np.nan,
            "whole_mean_within_mal_auroc": float(rw["mean_within_cohort_malignancy_auroc"]) if rw else np.nan,
            "roi_dataset_id_macro_auroc": float(rr["dataset_id_macro_auroc"]),
            "roi_dataset_id_acc": float(rr["dataset_id_accuracy"]),
            "roi_pooled_mal_auroc": float(rr["pooled_malignancy_auroc"]),
            "roi_mean_within_mal_auroc": float(rr["mean_within_cohort_malignancy_auroc"]),
            "source": "stage1_summary_json",
        })
        payload[mk] = {"model_label": ml, "group": grp, "whole3c": rw, "roi3c": rr}

    df_out = pd.DataFrame(rows)
    assert len(df_out) == 24
    df_out.to_csv(OUT_S15 / "Table_S15_6_dataset_id_pure_public_3coh.csv", index=False)
    (OUT_S15 / "dataset_id_pure_public_3coh.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[S1.5-6] Saved unified 24-encoder pure-public 3-cohort Dataset-ID table in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
