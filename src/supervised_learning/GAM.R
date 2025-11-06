# --- GAM.R --- #
source("~/University/2nd_year/1Q/ML/final_project/src/supervised_learning/data_prep.R")

# -------- Logistic fallback (used inside GAM wrapper) --------
fit_predict_logit <- function(train, test, target) {
  f <- as.formula(paste(target, "~ ."))
  mod <- glm(f, data = train, family = binomial())
  prob <- as.numeric(predict(mod, newdata = test, type = "response"))
  list(prob = prob, model = mod)
}

# -------- GAM wrapper (smooths on selected vars, otherwise linear) --------
fit_predict_gam <- function(train, test, target) {
  train <- as.data.frame(train)
  test  <- as.data.frame(test)
  
  # Candidates for smooths – tweak if needed
  candidates <- intersect(c("q1", "q22", "q52"), names(train))
  uniq <- if (length(candidates)) {
    sapply(train[, candidates, drop = FALSE], function(x) length(unique(x)))
  } else {
    numeric(0)
  }
  
  smooth_vars <- names(uniq[uniq >= 6])
  linear_vars <- setdiff(names(train), c(target))
  
  rhs_terms <- character(0)
  if (length(smooth_vars) > 0) {
    for (v in smooth_vars) {
      n_u <- length(unique(train[[v]]))
      k_v <- min(max(5, n_u - 1), 10)
      rhs_terms <- c(rhs_terms, paste0("s(", v, ", k=", k_v, ")"))
    }
    linear_vars <- setdiff(linear_vars, smooth_vars)
  }
  rhs_terms <- c(rhs_terms, linear_vars)
  rhs <- if (length(rhs_terms) > 0) paste(rhs_terms, collapse = " + ") else "1"
  f <- as.formula(paste(target, "~", rhs))
  
  res <- tryCatch({
    mod <- mgcv::gam(f, data = train, family = binomial(),
                     method = "REML", select = TRUE)
    prob <- as.numeric(predict(mod, newdata = test, type = "response"))
    list(prob = prob, model = mod)
  }, error = function(e) {
    message("GAM failed (", e$message, ") — falling back to Logistic Regression.")
    fit_predict_logit(train, test, target)
  })
  
  res
}

cv_results_list       <- list()
holdout_results_list  <- list()
holdout_preds_list    <- list()
gam_smooth_info_list  <- list()   # store smooth term summary per target

for (target in targets) {
  cat("\n============================\nGAM – Target:", target, "\n============================\n")
  
  # restrict to predictors + this target
  cols_to_keep <- intersect(c(target, predictors), names(train_ext))
  df_tr <- train_ext[, cols_to_keep, drop = FALSE]
  df_te <- test_ext[,  cols_to_keep, drop = FALSE]
  
  df_tr[[target]] <- factor(df_tr[[target]], levels = c(0,1))
  df_te[[target]] <- factor(df_te[[target]], levels = c(0,1))
  
  # -------------------- 5-fold CV --------------------
  set.seed(42)
  folds <- caret::createFolds(df_tr[[target]], k = 5,
                              list = TRUE, returnTrain = FALSE)
  fold_metrics <- tibble()
  
  for (i in seq_along(folds)) {
    test_idx  <- folds[[i]]
    train_cv  <- df_tr[-test_idx, , drop = FALSE]
    test_cv   <- df_tr[ test_idx, , drop = FALSE]
    
    truth_cv <- as.numeric(as.character(test_cv[[target]]))
    gam_res  <- fit_predict_gam(train_cv, test_cv, target)
    
    m_gam <- metric_block(truth_cv, gam_res$prob) %>%
      dplyr::mutate(model = "GAM", fold = i)
    
    fold_metrics <- dplyr::bind_rows(fold_metrics, m_gam)
  }
  
  cv_summary <- fold_metrics %>%
    dplyr::group_by(model) %>%
    dplyr::summarise(
      ROC_AUC  = mean(roc_auc,   na.rm = TRUE),
      PR_AUC   = mean(pr_auc,    na.rm = TRUE),
      ACC      = mean(acc,       na.rm = TRUE),
      F1       = mean(f1,        na.rm = TRUE),
      LOG_LOSS = mean(log_loss,  na.rm = TRUE),
      BRIER    = mean(brier,     na.rm = TRUE),
      MSE      = mean(mse,       na.rm = TRUE),
      .groups  = "drop"
    ) %>%
    dplyr::mutate(Target = target) %>%
    dplyr::select(Target, model, ROC_AUC, PR_AUC, ACC, F1, LOG_LOSS, BRIER, MSE)
  
  cat("\n--- GAM 5-fold CV results (train 80%) for", target, "---\n")
  print(cv_summary)
  cv_results_list[[target]] <- cv_summary
  
  # -------------------- Fit on full train & evaluate holdout --------------------
  truth_te <- as.numeric(as.character(df_te[[target]]))
  gam_full <- fit_predict_gam(df_tr, df_te, target)
  
  # Store holdout probs
  holdout_preds_list[[target]] <- tibble::tibble(
    Target = target,
    truth  = truth_te,
    GAM    = gam_full$prob
  )
  
  holdout_tbl <- metric_block(truth_te, gam_full$prob) %>%
    dplyr::mutate(model = "GAM", Target = target) %>%
    dplyr::select(Target, model, threshold,
                  roc_auc, pr_auc, acc, f1, log_loss, brier, mse)
  
  cat("\n--- GAM External 20% holdout results for", target, "---\n")
  print(holdout_tbl)
  holdout_results_list[[target]] <- holdout_tbl
  
  # -------------------- Smooth term summary --------------------
  gam_model <- gam_full$model
  sTab <- tryCatch(summary(gam_model)$s.table, error = function(e) NULL)
  if (!is.null(sTab)) {
    sTab_df <- as.data.frame(sTab)
    sTab_df$term <- rownames(sTab)
    rownames(sTab_df) <- NULL
    sTab_df$Target <- target
    gam_smooth_info_list[[target]] <- sTab_df
    cat("\nGAM smooth terms (edf) for ", target, ":\n", sep = "")
    print(sTab_df)
  } else {
    cat("\n(No smooth terms or GAM fallback used for ", target, ".)\n", sep = "")
  }
  
  # -------------------- Save smooth plots to file --------------------
  # One PNG per target with all smooths (if available)
  try({
    png_filename <- paste0("gam_smooths_", target, ".png")
    png(png_filename, width = 1400, height = 900, res = 150)
    plot(gam_model, pages = 1, se = TRUE, rug = TRUE)
    dev.off()
    cat("Saved smooth plots for", target, "to", png_filename, "\n")
  }, silent = TRUE)
}

# ==================================
# Combine results across targets
# ==================================
cv_results_all      <- dplyr::bind_rows(cv_results_list)
holdout_results_all <- dplyr::bind_rows(holdout_results_list)
holdout_preds_all   <- dplyr::bind_rows(holdout_preds_list)
gam_smooth_info_all <- if (length(gam_smooth_info_list)) {
  dplyr::bind_rows(gam_smooth_info_list)
} else {
  tibble::tibble()
}

readr::write_csv(cv_results_all,      "gam_cv_results.csv")
readr::write_csv(holdout_results_all, "gam_holdout_results.csv")
if (nrow(gam_smooth_info_all) > 0) {
  readr::write_csv(gam_smooth_info_all, "gam_smooth_terms_summary.csv")
}

# ==================================
# Plots – CV metrics
# ==================================
ggplot(cv_results_all, aes(x = Target, y = ROC_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "GAM – 5-fold CV ROC-AUC by Target",
       x = "Target outcome", y = "Mean ROC-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = PR_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "GAM – 5-fold CV PR-AUC by Target",
       x = "Target outcome", y = "Mean PR-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = LOG_LOSS, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "GAM – 5-fold CV Log-Loss (lower = better)",
       x = "Target outcome", y = "Mean Log-Loss") +
  theme_minimal()

# ==================================
# Holdout PR curves, ROC curves, calibration
# ==================================
holdout_long <- holdout_preds_all %>%
  tidyr::pivot_longer(cols = "GAM", names_to = "model", values_to = "prob") %>%
  dplyr::mutate(truth_fac = factor(truth, levels = c(0,1)))

# ---- Precision–Recall curves ----
pr_curves <- holdout_long %>%
  dplyr::group_by(Target) %>%
  dplyr::summarise(
    curve = list(
      yardstick::pr_curve(
        tibble::tibble(truth = truth_fac, prob = prob),
        truth, prob, event_level = "second"
      )
    ),
    .groups = "drop"
  ) %>%
  tidyr::unnest(curve)

ggplot(pr_curves, aes(x = recall, y = precision)) +
  geom_path() +
  facet_wrap(~ Target, scales = "free") +
  theme_minimal() +
  labs(title = "GAM – Precision–Recall curves (holdout)",
       x = "Recall", y = "Precision")

# ---- ROC curves using pROC ----
png("gam_roc_holdout.png", width = 1400, height = 500, res = 150)
par(mfrow = c(1,3), mar = c(4,4,2,1))
for (tg in targets) {
  tmp <- holdout_long %>% dplyr::filter(Target == tg)
  roc_obj <- pROC::roc(response = tmp$truth, predictor = tmp$prob, quiet = TRUE)
  plot(roc_obj, main = paste("GAM ROC –", tg))
  legend("bottomright",
         legend = sprintf("AUC = %.3f", pROC::auc(roc_obj)),
         bty = "n")
}
dev.off()

# ---- Calibration plots ----
calib_bins <- holdout_long %>%
  dplyr::mutate(bin = cut(prob, breaks = seq(0,1,0.05), include.lowest = TRUE)) %>%
  dplyr::group_by(Target, bin) %>%
  dplyr::summarise(
    pred = mean(prob),
    obs  = mean(truth),
    n    = n(),
    .groups = "drop"
  )

ggplot(calib_bins, aes(x = pred, y = obs, size = n)) +
  geom_abline(linetype = 2) +
  geom_point(alpha = 0.8) +
  facet_wrap(~ Target) +
  coord_equal(xlim = c(0,1), ylim = c(0,1)) +
  theme_minimal() +
  labs(title = "GAM – Calibration (holdout)",
       x = "Predicted probability", y = "Observed frequency")

# ==================================
# Bias–Variance for GAM (bootstrap)
# ==================================
decompose_bv_gam <- function(target, B = 20) {
  cols_to_keep <- intersect(c(target, predictors), names(train_ext))
  tr <- train_ext[, cols_to_keep, drop = FALSE]
  te <- test_ext[,  cols_to_keep, drop = FALSE]
  
  tr[[target]] <- factor(tr[[target]], levels = c(0,1))
  te[[target]] <- factor(te[[target]], levels = c(0,1))
  
  truth <- as.numeric(as.character(te[[target]]))
  n_tr  <- nrow(tr)
  
  get_prob_boot <- function() {
    idx <- sample.int(n_tr, size = n_tr, replace = TRUE)  # bootstrap resample
    tr_boot <- tr[idx, , drop = FALSE]
    res <- fit_predict_gam(tr_boot, te, target)
    as.numeric(res$prob)
  }
  
  preds_mat <- replicate(B, get_prob_boot())
  mean_pred <- rowMeans(preds_mat, na.rm = TRUE)
  bias2     <- mean((mean_pred - truth)^2, na.rm = TRUE)
  variance  <- mean(apply(preds_mat, 1, var), na.rm = TRUE)
  
  tibble::tibble(
    Target   = target,
    model    = "GAM",
    bias2    = bias2,
    variance = variance,
    mse_est  = bias2 + variance
  )
}

bv_gam <- purrr::map_dfr(targets, decompose_bv_gam)
readr::write_csv(bv_gam, "gam_bias_variance.csv")
print(bv_gam)