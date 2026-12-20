#!/usr/bin/env Rscript
# Standalone R verification directly from bundled case-level CSVs (requires pROC).
options(stringsAsFactors = FALSE, warn = 1)
suppressPackageStartupMessages(library(pROC))

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)][1])
root <- if (is.na(script_path)) "." else dirname(normalizePath(script_path))
br <- read.csv(file.path(root, "data", "case_ledger_breast_n252.csv"))
whu <- read.csv(file.path(root, "data", "case_ledger_busi_whu_n816.csv"))

# 1. Exact BrEaST n = 252 pair-count shift
r_ord <- pROC::roc(br$label, br$birads_ordinal_6level, levels = c(0, 1), direction = "<", quiet = TRUE)
r_int <- pROC::roc(br$label, br$birads_collapsed_integer, levels = c(0, 1), direction = "<", quiet = TRUE)
tst <- pROC::roc.test(r_int, r_ord, method = "delong", paired = TRUE)
delta <- as.numeric(pROC::auc(r_int) - pROC::auc(r_ord))
stopifnot(abs(delta - (-3515 / 30184)) < 1e-12)

# 2. Primary 6 dual Holm-6 on BrEaST n = 252
models <- c("resnet50_frozen", "effnetb0_frozen", "usfm_lp", "usfm_lora", "usfmae_lp", "usfmae_lora")
p_ord <- vapply(models, function(m) pROC::roc.test(pROC::roc(br$label, br[[paste0("logit_", m)]], levels = c(0, 1), direction = "<", quiet = TRUE), r_ord, method = "delong", paired = TRUE)$p.value, numeric(1))
p_int <- vapply(models, function(m) pROC::roc.test(pROC::roc(br$label, br[[paste0("logit_", m)]], levels = c(0, 1), direction = "<", quiet = TRUE), r_int, method = "delong", paired = TRUE)$p.value, numeric(1))
h_ord <- stats::p.adjust(p_ord, method = "holm")
h_int <- stats::p.adjust(p_int, method = "holm")

# 3. BUSI-WHU Holm-5 vs unified ResNet-50
r_r50_w <- pROC::roc(whu$label, whu$logit_resnet50_frozen, levels = c(0, 1), direction = "<", quiet = TRUE)
p_whu <- vapply(models[-1], function(m) pROC::roc.test(pROC::roc(whu$label, whu[[paste0("logit_", m)]], levels = c(0, 1), direction = "<", quiet = TRUE), r_r50_w, method = "delong", paired = TRUE)$p.value, numeric(1))
h_whu <- stats::p.adjust(p_whu, method = "holm")

cat(sprintf("[PASS R %s] BrEaST shift=%.9f (DeLong P=%.3e); All-6 vs Full Holm-6 max P=%.4f; USFM-LoRA vs Collapsed Holm-6 P=%.4f; WHU R50=%.6f (USFM-LoRA Holm-5 P=%.3e)\n",
            paste(R.version$major, R.version$minor, sep = "."), delta, tst$p.value, max(h_ord), h_int["usfm_lora"], as.numeric(pROC::auc(r_r50_w)), h_whu["usfm_lora"]))
