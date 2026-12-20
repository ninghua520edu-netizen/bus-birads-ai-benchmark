#!/usr/bin/env Rscript
# Independent Paper 1 v3.2_npjdm R 4.5.3 Dual-Engine Verification Script.
# Verifies all unified v3.2 deterministic point AUROCs (incl. all 30 Table 2 cells across
# 5 cohorts x 6 models, BrEaST 5 subsets, calc25, Fixed-Box-50% subsets), paired DeLong
# tests (Table 2 vs unified ResNet-50, BrEaST dual comparator families, ROI contrasts,
# post-hoc ViT vs R50), Holm multiplicity families (WHU Holm-5 + BrEaST dual Holm-6),
# BI-RADS 4 within-subcategory tie-breaking, exact unrounded 2% DCA NB & delta-NB,
# and exact Clopper-Pearson binomial CIs.
options(stringsAsFactors = FALSE, warn = 1)
suppressPackageStartupMessages({
  library(pROC)
  library(jsonlite)
})

default_in <- "data/v32_r_verify_inputs.json"
default_out <- "data/v32_r_verification_receipt.json"
input_path <- Sys.getenv("R_VERIFY_INPUT", unset = default_in)
receipt_path <- Sys.getenv("R_VERIFY_RECEIPT", unset = default_out)
if (!file.exists(input_path)) stop("R_VERIFY_INPUT is missing: ", input_path)

rv <- R.version.string
version_ok <- identical(paste(R.version$major, R.version$minor, sep = "."), "4.5.3")
if (!version_ok) stop("R 4.5.3 is required; found ", rv)

x <- jsonlite::fromJSON(input_path, simplifyVector = FALSE)

failures <- character()
note_failure <- function(id, message) failures <<- c(failures, paste0(id, ": ", message))

num <- function(v) {
  z <- suppressWarnings(as.numeric(v))
  if (length(z) != 1L || !is.finite(z)) stop("Expected one finite numeric value")
  z
}
vec_num <- function(v) {
  z <- suppressWarnings(as.numeric(unlist(v, use.names = FALSE)))
  if (!length(z) || any(!is.finite(z))) stop("Expected a nonempty finite numeric vector")
  z
}
vec_y <- function(v) {
  z <- as.integer(unlist(v, use.names = FALSE))
  if (!length(z) || any(is.na(z)) || !all(z %in% c(0L, 1L)) || length(unique(z)) != 2L) {
    stop("Outcome vector must contain both binary classes")
  }
  z
}
safe <- function(id, expr) {
  tryCatch(expr, error = function(e) {
    note_failure(id, conditionMessage(e))
    NULL
  })
}
close_abs <- function(a, b, tol) is.finite(a) && is.finite(b) && abs(a - b) <= tol
same_sig <- function(a, b) identical(a < 0.05, b < 0.05)

# 1. AUROC via pROC::roc
auc_results <- vector("list", length(x$auc))
for (i in seq_along(x$auc)) {
  item <- x$auc[[i]]
  auc_results[[i]] <- safe(item$id, {
    y <- vec_y(item$y)
    scores <- vec_num(item$scores)
    if (length(y) != length(scores) || length(y) != as.integer(item$n)) stop("AUROC count mismatch")
    roc_obj <- pROC::roc(response = y, predictor = scores, levels = c(0, 1), direction = "<", quiet = TRUE, ci = FALSE)
    r_auc <- as.numeric(pROC::auc(roc_obj))
    py_auc <- num(item$py_auc)
    diff_v <- abs(r_auc - py_auc)
    passed <- close_abs(r_auc, py_auc, 1e-6)
    if (!passed) note_failure(item$id, paste("AUROC diff", diff_v))
    list(id = item$id, n = length(y), py_auc = py_auc, r_auc = r_auc, abs_diff = diff_v, tolerance = 1e-6, passed = passed)
  })
}

# 2. Paired DeLong via pROC::roc.test
delong_results <- vector("list", length(x$delong))
delong_r_p_map <- new.env(hash = TRUE, parent = emptyenv())
for (i in seq_along(x$delong)) {
  item <- x$delong[[i]]
  delong_results[[i]] <- safe(item$id, {
    y <- vec_y(item$y)
    s1 <- vec_num(item$scores_1)
    s2 <- vec_num(item$scores_2)
    if (length(y) != length(s1) || length(y) != length(s2) || length(y) != as.integer(item$n)) stop("DeLong count mismatch")
    r1 <- pROC::roc(y, s1, levels = c(0, 1), direction = "<", quiet = TRUE, ci = FALSE)
    r2 <- pROC::roc(y, s2, levels = c(0, 1), direction = "<", quiet = TRUE, ci = FALSE)
    tst <- pROC::roc.test(r1, r2, method = "delong", paired = TRUE, alternative = "two.sided", conf.level = 0.95)
    r_delta <- unname(as.numeric(pROC::auc(r1)) - as.numeric(pROC::auc(r2)))
    r_p <- as.numeric(tst$p.value)
    assign(item$id, r_p, envir = delong_r_p_map)
    py_delta <- num(item$py_delta_auc)
    py_p <- num(item$py_p_value)
    d_diff <- abs(r_delta - py_delta)
    p_diff <- abs(r_p - py_p)
    sig_same <- same_sig(r_p, py_p)
    passed <- close_abs(r_delta, py_delta, 1e-6) && close_abs(r_p, py_p, 1e-4) && sig_same
    if (!passed) note_failure(item$id, paste("DeLong mismatch", d_diff, p_diff, sig_same))
    list(id = item$id, n = length(y), py_delta_auc = py_delta, r_delta_auc = r_delta, delta_auc_abs_diff = d_diff,
         py_p_value = py_p, r_p_value = r_p, p_abs_diff = p_diff, same_significance = sig_same, passed = passed)
  })
}

# 3. Holm multiplicity families via stats::p.adjust(method = "holm")
holm_results <- vector("list", length(x$holm6))
for (i in seq_along(x$holm6)) {
  item <- x$holm6[[i]]
  holm_results[[i]] <- safe(item$id, {
    ids <- as.character(unlist(item$delong_ids, use.names = FALSE))
    r_raw_p <- vapply(ids, function(k) {
      if (!exists(k, envir = delong_r_p_map, inherits = FALSE)) stop("Missing DeLong ID: ", k)
      get(k, envir = delong_r_p_map, inherits = FALSE)
    }, numeric(1))
    r_holm <- as.numeric(stats::p.adjust(r_raw_p, method = "holm"))
    py_holm <- vec_num(item$py_holm)
    if (length(r_holm) != length(py_holm)) stop("Holm vector length mismatch")
    max_diff <- max(abs(r_holm - py_holm))
    sig_same <- all((r_holm < 0.05) == (py_holm < 0.05))
    passed <- is.finite(max_diff) && max_diff <= 1e-4 && sig_same
    if (!passed) note_failure(item$id, paste("Holm mismatch", max_diff, sig_same))
    list(id = item$id, subset_id = item$subset_id, comparator = item$comparator,
         py_holm = py_holm, r_holm = r_holm, max_abs_diff = max_diff, same_significance = sig_same, passed = passed)
  })
}

# 4. BI-RADS 4 tie-breaking
tiebreak_results <- vector("list", length(x$birads4_tiebreak))
for (i in seq_along(x$birads4_tiebreak)) {
  item <- x$birads4_tiebreak[[i]]
  tiebreak_results[[i]] <- safe(item$id, {
    y <- vec_y(item$y); bo <- vec_num(item$bir_ord); sc <- vec_num(item$scores)
    p_bo <- bo[y == 1L]; n_bo <- bo[y == 0L]
    p_sc <- sc[y == 1L]; n_sc <- sc[y == 0L]
    so <- outer(p_bo, n_bo, ">") * 1.0 + outer(p_bo, n_bo, "==") * 0.5
    m4 <- outer(p_sc, n_sc, ">") * 1.0 + outer(p_sc, n_sc, "==") * 0.5
    same <- (so == 0.5)
    r_pairs <- as.integer(sum(same))
    r_ord_auc <- mean(so)
    r_cond <- mean(m4[same])
    r_gain <- (r_cond - 0.5) * mean(same)
    r_plus <- r_ord_auc + r_gain
    max_d <- max(abs(r_cond - num(item$py_conditional_auc)), abs(r_gain - num(item$py_tiebreak_gain)), abs(r_plus - num(item$py_ordinal_plus_tiebreak)))
    passed <- identical(r_pairs, as.integer(item$py_same_grade_pairs)) && max_d <= 1e-10
    if (!passed) note_failure(item$id, paste("Tie-break mismatch", r_pairs, max_d))
    list(id = item$id, model_key = item$model_key, r_same_grade_pairs = r_pairs,
         py_conditional_auc = num(item$py_conditional_auc), r_conditional_auc = r_cond,
         py_tiebreak_gain = num(item$py_tiebreak_gain), r_tiebreak_gain = r_gain,
         py_ordinal_plus_tiebreak = num(item$py_ordinal_plus_tiebreak), r_ordinal_plus_tiebreak = r_plus,
         max_abs_diff = max_d, passed = passed)
  })
}

# 5. Exact unrounded 2% BI-RADS 4 DCA
dca_results <- vector("list", length(x$dca_2pct))
for (i in seq_along(x$dca_2pct)) {
  item <- x$dca_2pct[[i]]
  dca_results[[i]] <- safe(item$id, {
    y <- vec_y(item$y); pr <- vec_num(item$probs); pt <- num(item$threshold); n <- length(y)
    w <- pt / (1.0 - pt)
    spared <- as.integer(sum(pr < pt & y == 0L))
    missed <- as.integer(sum(pr < pt & y == 1L))
    n1 <- sum(y == 1L); n0 <- sum(y == 0L)
    r_nb_all <- (n1 - n0 * w) / n
    r_nb <- ((n1 - missed) - (n0 - spared) * w) / n
    r_dnb <- r_nb - r_nb_all
    max_d <- max(abs(r_nb - num(item$py_nb)), abs(r_dnb - num(item$py_delta_nb)))
    passed <- identical(spared, as.integer(item$py_benign_spared)) && identical(missed, as.integer(item$py_malignant_missed)) && max_d <= 1e-10
    if (!passed) note_failure(item$id, paste("DCA mismatch", spared, missed, max_d))
    list(id = item$id, calibration = item$calibration, model_key = item$model_key,
         r_benign_spared = spared, r_malignant_missed = missed,
         py_nb = num(item$py_nb), r_nb = r_nb, py_delta_nb = num(item$py_delta_nb), r_delta_nb = r_dnb,
         max_abs_diff = max_d, passed = passed)
  })
}

# 6. Clopper-Pearson binomial CIs via stats::binom.test
binom_results <- vector("list", length(x$binom_ci))
for (i in seq_along(x$binom_ci)) {
  item <- x$binom_ci[[i]]
  binom_results[[i]] <- safe(item$id, {
    k <- as.integer(item$k); n <- as.integer(item$n)
    bt <- stats::binom.test(k, n, conf.level = 0.95)
    r_rate <- k / n; r_lo <- as.numeric(bt$conf.int[1]); r_hi <- as.numeric(bt$conf.int[2])
    max_d <- max(abs(r_rate - num(item$py_rate)), abs(r_lo - num(item$py_lo)), abs(r_hi - num(item$py_hi)))
    passed <- max_d <= 1e-7
    if (!passed) note_failure(item$id, paste("Binom CI mismatch", max_d))
    list(id = item$id, k = k, n = n, py_rate = num(item$py_rate), r_rate = r_rate,
         py_lo = num(item$py_lo), r_lo = r_lo, py_hi = num(item$py_hi), r_hi = r_hi,
         max_abs_diff = max_d, passed = passed)
  })
}

count_pass <- function(res) {
  flags <- vapply(res, function(z) is.list(z) && isTRUE(z$passed), logical(1))
  list(n = length(res), n_passed = sum(flags), all_passed = all(flags))
}
max_metric <- function(res, field) {
  vals <- vapply(res, function(z) if (is.list(z) && !is.null(z[[field]])) as.numeric(z[[field]]) else NA_real_, numeric(1))
  vals <- vals[is.finite(vals)]
  if (!length(vals)) 0.0 else max(vals)
}

counts <- list(
  auc = length(x$auc), delong = length(x$delong), holm6 = length(x$holm6),
  birads4_tiebreak = length(x$birads4_tiebreak), dca_2pct = length(x$dca_2pct), binom_ci = length(x$binom_ci)
)
expected <- x$coverage_expected
coverage_ok <- identical(as.integer(unlist(counts)), as.integer(unlist(expected)[names(counts)]))
if (!coverage_ok) note_failure("coverage", "R counts differ from declared coverage_expected")

status <- list(
  auc = count_pass(auc_results), delong = count_pass(delong_results), holm6 = count_pass(holm_results),
  birads4_tiebreak = count_pass(tiebreak_results), dca_2pct = count_pass(dca_results), binom_ci = count_pass(binom_results)
)
max_by_cat <- list(
  auc = max_metric(auc_results, "abs_diff"), delong_delta = max_metric(delong_results, "delta_auc_abs_diff"),
  delong_p = max_metric(delong_results, "p_abs_diff"), holm6 = max_metric(holm_results, "max_abs_diff"),
  birads4_tiebreak = max_metric(tiebreak_results, "max_abs_diff"), dca_2pct = max_metric(dca_results, "max_abs_diff"),
  binom_ci = max_metric(binom_results, "max_abs_diff")
)
overall_max <- max(unlist(max_by_cat))
total_checks <- sum(unlist(counts))
total_passed <- sum(vapply(status, function(z) as.integer(z$n_passed), integer(1)))
all_passed <- coverage_ok && version_ok && !length(failures) && all(vapply(status, function(z) isTRUE(z$all_passed), logical(1)))

receipt <- list(
  schema_version = "v32_r_verification_receipt_v1",
  r_version = rv, r_version_required = "4.5.3", r_version_passed = version_ok,
  engines = list(
    auc = "pROC::roc", delong = "pROC::roc.test (paired DeLong)",
    holm6 = "stats::p.adjust (method='holm')",
    birads4_tiebreak = "base R exact discordant pair-matrix decomposition",
    dca_2pct = "base R exact unrounded net benefit",
    binom_ci = "stats::binom.test (exact Clopper-Pearson)"
  ),
  counts = counts, total_checks = total_checks, total_passed = total_passed,
  coverage_passed = coverage_ok, status = status,
  max_abs_diff_by_category = max_by_cat, overall_max_abs_diff = overall_max,
  all_passed = all_passed, failures = failures,
  provenance_scope = list(
    verified_in_R_4_5_3 = "All unified v3.2 Table 2 AUROCs (30 cells across 5 cohorts x 6 primary models) & paired DeLong vs unified ResNet-50 + WHU Holm-5; all 5 BrEaST subsets AUROCs, paired DeLong, and dual Holm-6; BI-RADS 4 tie-breaking; exact 2% DCA (Temp + Platt); calc25 & Fixed-Box-50% subset AUROCs; ROI same-scaling contrasts; and exact Clopper-Pearson CIs (DCIS 6 vs 4, R1/R2 dual denominators, BrEaST Youden specificity).",
    prior_block_scope = "Separately archived Stage 1–3 pure-public verification block (1,112 checks; max abs diff 2.618e-8, primarily from IRLS GLM/calibration tolerances)."
  ),
  results = list(
    auc = auc_results, delong = delong_results, holm6 = holm_results,
    birads4_tiebreak = tiebreak_results, dca_2pct = dca_results, binom_ci = binom_results
  )
)

jsonlite::write_json(receipt, receipt_path, auto_unbox = TRUE, pretty = TRUE, digits = NA, null = "null", na = "null")
cat(sprintf(
  "R 4.5.3 v3.2 verification: %s; %d/%d PASS (AUC=%d, DeLong=%d, Holm=%d, TieBreak=%d, DCA2pct=%d, BinomCI=%d); max_abs_diff=%.3e; failures=%d\n",
  if (all_passed) "PASS" else "FAIL",
  total_passed, total_checks,
  counts$auc, counts$delong, counts$holm6, counts$birads4_tiebreak, counts$dca_2pct, counts$binom_ci,
  overall_max, length(failures)
))
if (!all_passed) {
  cat(paste(failures, collapse = "\n"), "\n", file = stderr())
  quit(save = "no", status = 1L)
}
