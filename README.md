# Effect of Merging BI-RADS Subcategories on Breast Ultrasound AI Benchmarks

Code, case-level five-fold prediction ledgers, dual-engine (Python + R 4.5.3) deterministic verification scripts, and vector figure builders accompanying:

> **Effect of merging BI-RADS subcategories on breast ultrasound AI benchmarks**  
> Ninghua Yao†, Chang Liu†, Jingyang Xu†, Kun Wang*, and Shuchen Zhang*  
> Submitted to *npj Digital Medicine*

---

## 1. Zero-PHI Public Data Policy & Official Dataset Repositories

This repository contains **no raw ultrasound images, patient identifiers, or private clinical records**. All five cohorts analyzed (`2,670` analysis units across `3,815` retained images) are publicly available under **Creative Commons Attribution 4.0 (CC BY 4.0)** licenses:

| Cohort (Country) | Study Role | Analysis Units | Public Repository DOI | Primary Publication DOI |
|---|---|---:|---|---|
| **BUS-BRA** (Brazil) | Five-fold patient-disjoint OOF development | 1,064 patients (1,875 images) | [10.5281/zenodo.8231412](https://doi.org/10.5281/zenodo.8231412) | [10.1002/mp.16812](https://doi.org/10.1002/mp.16812) |
| **BrEaST** (Poland) | Paired 6-level (`2, 3, 4a–4c, 5`) vs merged (`2–5`) BI-RADS comparator | 252 index lesions (252 images) | [10.7937/9WKK-Q141](https://doi.org/10.7937/9WKK-Q141) | [10.1038/s41597-024-02984-z](https://doi.org/10.1038/s41597-024-02984-z) |
| **BUSI-WHU** (China) | External cross-architecture transfer | 816 patients (927 images) | [10.17632/k6cpmwybk3.3](https://doi.org/10.17632/k6cpmwybk3.3) | — |
| **BUSI Cairo** (Egypt) | External deduplicated cluster transfer | 497 cluster representatives (629 raw) | [10.5281/zenodo.21128640](https://doi.org/10.5281/zenodo.21128640) | [10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863) |
| **BUS-UCLM** (Spain) | Descriptive external patient-clustered cohort | 41 single-label units (36 patients) | [10.17632/7fvgj4jsp7.3](https://doi.org/10.17632/7fvgj4jsp7.3) | [10.1038/s41597-025-04562-3](https://doi.org/10.1038/s41597-025-04562-3) |

---

## 2. Repository Structure

```text
.
├── reproducibility_bundle/        # 3-second replay from saved 5-cohort prediction ledgers (<1e-12 parity)
│   ├── data/                      # Case-level prediction ledgers + locked BUS-BRA OOF cutoffs & calibration
│   ├── reference_tables/          # Reference statistical tables for automated regression assertions
│   ├── reproduce_tables.py        # Standalone Python verifier (AUROCs, tie counts, Holm P, DCA/downgrade)
│   └── verify_core_in_r.R         # Standalone R (pROC + stats) verifier for paired DeLong & Holm tests
├── verification_and_figures/      # Full 299-endpoint R 4.5.3 audit suite + Fig 1–6 & Fig S1–S2 plotters
│   ├── verify_all_299_in_r.R      # Verifies all 299 deterministic estimates against R 4.5.3 (<=8.94e-15)
│   ├── 01_make_v32_figures.py     # Vector PDF generator for Figs. 1–6 and Supplementary Figs. S1–S2
│   └── data/                      # Aggregated plot/verification summary inputs (zero raw images)
├── core_cnn_training/             # Patient-disjoint 5-fold BUS-BRA CNN training (ResNet-50, EfficientNet-B0)
│   ├── src/                       # Dataset loaders, patient-disjoint fold masks (seed 20260528), DeLong metrics
│   ├── scripts/                   # 00_download.py .. 06_birads_compare.py
│   ├── configs/                   # default.yaml (AdamW, bs=32, lr=1e-4, wd=1e-4, max 40 epochs, patience=8)
│   ├── tests/                     # Unit tests for patient-leakage prevention & mask/bbox perturbations
│   └── env/                       # Exact 182-package training pip freeze (torch==2.4.1+cu124) & GPU specs
├── foundation_and_controls/       # Ultrasound foundation models, shortcut perturbations & recalibration
│   ├── 01_train_eval_usfmae_and_lora_ladder.py     # USFM & USF-MAE frozen LP, LoRA-light (r=4) & LoRA (r=8)
│   ├── 02_masking_synthetic_ui_and_probing.py      # Fixed-Box-50%, 0-zoom synthetic UI & Dataset-ID probes
│   ├── 03a_multisource_frozen_probes.py            # Pooled training arms A1, A2, B (frozen representations)
│   ├── 03b_multisource_end2end_finetune.py         # Pooled training arms A1, A2, B (end-to-end / LoRA)
│   ├── 04_imagenet_vit_matched_scale_control.py    # Matched-scale ImageNet-ViT-B/16 LP & LoRA controls
│   ├── 05_preprocessing_letterbox_vs_stretch.py    # Aspect-preserving letterbox vs direct stretch controls
│   ├── 06_roi_crop_and_highres384_controls.py      # 384x384 whole-image & reference-mask ROI (+20%) crops
│   ├── 07_cairo_uclm_and_size_adjusted_bbox.py     # 63-bit DCT pHash clustering & size-adjusted BBox GLMs
│   ├── 08_local_platt_recalibration_200splits.py   # 200-split stratified & unstratified local Platt curves
│   ├── 09_whu_uclm_phash_dedup_sensitivity.py      # Duplicate-exclusion sensitivity (BUSI-WHU n=813, UCLM n=40)
│   └── 10_three_cohort_dataset_id_probes.py        # Out-of-sample 3-cohort Dataset-ID linear probes
├── requirements.txt
├── environment.yml
├── CODE_MANIFEST.sha256
└── LICENSE                        # MIT License
```

---

## 3. Quickstart: Instant Statistical & Dual-Engine Verification (No GPU Needed)

```bash
# 1. Verify prediction-bundle checksums and reproduce primary tables & Holm/DCA endpoints in Python:
cd reproducibility_bundle
shasum -a 256 -c MANIFEST_SHA256.txt
python3 reproduce_tables.py

# 2. Cross-check core paired DeLong tests & Holm adjustments in R (requires R with `pROC` and `jsonlite`):
Rscript verify_core_in_r.R

# 3. Run the complete 299-endpoint R deterministic audit across all cohorts, subsets, and models:
cd ../verification_and_figures
Rscript verify_all_299_in_r.R
```

---

## 4. Pretrained Backbone & Five-Fold Checkpoint SHA-256 Provenance

| Model / Pretrained Checkpoint | Filename | SHA-256 Digest |
|---|---|---|
| **USFM** (BEiT-B/16 pretrained) | `USFM_latest.pth` | `d5fdab3edd140e4ca61471bb4087f91cd7ff2ce270db71b9cab30feda881bd17` |
| **USF-MAE** (MAE ViT-B/16, OpenUS-46) | `USF-MAE_full_pretrain_43dataset_100epochs.pt` | `f815c629878c17136985af9f4fdc81c2cfa02a94e4d992c026699957f75ccb66` |
| **ResNet-50** (BUS-BRA fold 1..5) | `fold1_model.pt` .. `fold5_model.pt` | `0319e8cd..` / `70e80646..` / `60a15535..` / `5d86a150..` / `4982ca0d..` |

---

## 5. License

Released under the [MIT License](LICENSE). Each public ultrasound dataset remains governed by its original Creative Commons Attribution 4.0 license and data-custodian citation terms.
