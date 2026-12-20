# Breast ultrasound benchmark: prediction-level reproducibility archive

**Article:** *Effect of merging BI-RADS subcategories on breast ultrasound AI benchmarks*

This archive starts from saved predictions. It provides analysis-unit outcomes,
model logits, development-locked calibration parameters and reference tables.
It does not include the model training, image perturbation, bootstrap or local
calibration pipelines.

- `data/` contains one ledger for each of the five cohorts and the BUS-BRA
  parameter locks. BUS-BRA scores are out of fold; external primary scores use
  the mean raw logit across five fold checkpoints. The Cairo ledger includes
  the 629 frames and indicates the 497 retained cluster representatives.
  BUS-UCLM identifiers link 41 lesion units to 36 patients.
- `reference_tables/` contains the original v3.2 numerical exports. Their
  filenames retain the original analysis numbering. The comparator analyses
  appear in main Table 3 and Supplementary Table S2; decisions appear in
  Supplementary Table S11. Main Table 2 reports discrimination point estimates
  with confidence intervals from the separate bootstrap analysis.
- `MANIFEST_SHA256.txt` lists checksums for the files in this archive.

## Replay

From this directory, using Python with NumPy, pandas, SciPy and scikit-learn,
or R with pROC:

```sh
python3 reproduce_tables.py
Rscript verify_core_in_r.R
```

The Python script writes selected AUROC, model-versus-comparator and 2% decision
curve estimates and downgrade counts to `reproduced_outputs/`. Its tolerance
checks apply to the merged AUROC, Holm P-value and 2% incremental net-benefit
fields compared to the reference CSVs. The R script separately checks the
BrEaST recoding shift, computes the full-cohort BrEaST adjusted comparisons and
computes the BUSI-WHU contrasts. Neither script reruns the larger historical
verification described in Supplementary Table S18.
