# --- XGB.R - XGBoost for q29, q35, q42 --- #
source("~/University/2nd_year/1Q/ML/final_project/src/supervised_learning/data_prep.R") # data prep

# -------- XGBoost wrapper (binary:logistic) --------
fit_predict_xgb <- function(train, test, target) {
  xvars <- setdiff(names(train), target)
  
  # Features as numeric matrix
  X_train <- as.matrix(train[, xvars, drop = FALSE])
  X_test  <- as.matrix(test[,  xvars, drop = FALSE])
  
  # Labels as 0/1 numeric
  y_train <- as.numeric(as.character(train[[target]]))
  y_test  <- as.numeric(as.character(test[[target]]))
  
  dtr <- xgboost::xgb.DMatrix(data = X_train, label = y_train)
  dte <- xgboost::xgb.DMatrix(data = X_test,  label = y_test)
  
  params <- list(
    objective        = "binary:logistic",
    eval_metric      = "aucpr",
    eta              = 0.05,
    max_depth        = 5,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 2,
    lambda           = 1.0,
    tree_method      = "hist",
    predictor        = "cpu_predictor"
  )
  
  bst <- xgboost::xgb.train(
    params  = params,
    data    = dtr,
    nrounds = 1500,
    watchlist = list(train = dtr, eval = dte),
    early_stopping_rounds = 50,
    verbose = 0
  )
  
  best_iter <- if (!is.null(bst$best_iteration)) bst$best_iteration else bst$best_ntreelimit
  if (is.null(best_iter)) best_iter <- bst$niter
  
  pr <- predict(bst, dte, iteration_range = c(0, best_iter))
  list(prob = as.numeric(pr), model = bst)
}

cv_results_list      <- list()
holdout_results_list <- list()
holdout_preds_list   <- list()
xgb_importance_list  <- list()

for (target in targets) {
  cat("\n============================\nXGB – Target:", target, "\n============================\n")
  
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
  fold_metrics <- tibble::tibble()
  
  for (i in seq_along(folds)) {
    test_idx  <- folds[[i]]
    train_cv  <- df_tr[-test_idx, , drop = FALSE]
    test_cv   <- df_tr[ test_idx, , drop = FALSE]
    
    truth_cv <- as.numeric(as.character(test_cv[[target]]))
    xgb_res  <- fit_predict_xgb(train_cv, test_cv, target)
    
    m_xgb <- metric_block(truth_cv, xgb_res$prob) %>%
      dplyr::mutate(model = "XGB", fold = i)
    
    fold_metrics <- dplyr::bind_rows(fold_metrics, m_xgb)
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
  
  cat("\n--- XGB 5-fold CV results (train 80%) for", target, "---\n")
  print(cv_summary)
  cv_results_list[[target]] <- cv_summary
  
  # -------------------- Fit on full train & evaluate holdout --------------------
  truth_te <- as.numeric(as.character(df_te[[target]]))
  xgb_full <- fit_predict_xgb(df_tr, df_te, target)
  
  # Store holdout probs
  holdout_preds_list[[target]] <- tibble::tibble(
    Target = target,
    truth  = truth_te,
    XGB    = xgb_full$prob
  )
  
  holdout_tbl <- metric_block(truth_te, xgb_full$prob) %>%
    dplyr::mutate(model = "XGB", Target = target) %>%
    dplyr::select(Target, model, threshold,
                  roc_auc, pr_auc, acc, f1, log_loss, brier, mse)
  
  cat("\n--- XGB External 20% holdout results for", target, "---\n")
  print(holdout_tbl)
  holdout_results_list[[target]] <- holdout_tbl
  
  # -------------------- Variable importance (gain) --------------------
  # xgb.importance returns a data.frame with Feature, Gain, Cover, Frequency
  imp <- xgboost::xgb.importance(model = xgb_full$model)
  if (!is.null(imp) && nrow(imp) > 0) {
    imp_tbl <- imp %>%
      dplyr::as_tibble() %>%
      dplyr::mutate(Target = target) %>%
      dplyr::rename(variable = Feature,
                    gain = Gain,
                    cover = Cover,
                    freq = Frequency) %>%
      dplyr::arrange(dplyr::desc(gain)) %>%
      dplyr::slice(1:20)
    
    xgb_importance_list[[target]] <- imp_tbl
    
    cat("\nTop XGB features by gain for ", target, ":\n", sep = "")
    print(imp_tbl)
  } else {
    cat("\n(No XGB importance available for ", target, ")\n", sep = "")
  }
}

# ==================================
# Combine results across targets
# ==================================
cv_results_all      <- dplyr::bind_rows(cv_results_list)
holdout_results_all <- dplyr::bind_rows(holdout_results_list)
holdout_preds_all   <- dplyr::bind_rows(holdout_preds_list)
xgb_importance_all  <- if (length(xgb_importance_list)) {
  dplyr::bind_rows(xgb_importance_list)
} else {
  tibble::tibble()
}

readr::write_csv(cv_results_all,      "xgb_cv_results.csv")
readr::write_csv(holdout_results_all, "xgb_holdout_results.csv")
if (nrow(xgb_importance_all) > 0) {
  readr::write_csv(xgb_importance_all, "xgb_importance_top20.csv")
}

# ==================================
# Plots - CV metrics
# ==================================
ggplot(cv_results_all, aes(x = Target, y = ROC_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "XGB – 5-fold CV ROC-AUC by Target",
       x = "Target outcome", y = "Mean ROC-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = PR_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "XGB – 5-fold CV PR-AUC by Target",
       x = "Target outcome", y = "Mean PR-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = LOG_LOSS, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "XGB – 5-fold CV Log-Loss (lower = better)",
       x = "Target outcome", y = "Mean Log-Loss") +
  theme_minimal()

# ==================================
# Plot - feature importance
# ==================================
if (nrow(xgb_importance_all) > 0) {
  ggplot(xgb_importance_all,
         aes(x = reorder(variable, gain), y = gain)) +
    geom_col() +
    coord_flip() +
    facet_wrap(~ Target, scales = "free_y") +
    labs(title = "XGB – Top 20 features by gain per target",
         x = "Feature", y = "Gain") +
    theme_minimal()
}

# ==================================
# Holdout PR curves, ROC curves, calibration
# ==================================
holdout_long <- holdout_preds_all %>%
  tidyr::pivot_longer(cols = "XGB", names_to = "model", values_to = "prob") %>%
  dplyr::mutate(truth_fac = factor(truth, levels = c(0,1))) %>%
  dplyr::filter(is.finite(prob))

# ---- Precision–Recall curves ----
if (nrow(holdout_long) > 0) {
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
    labs(title = "XGB – Precision–Recall curves (holdout)",
         x = "Recall", y = "Precision")
}

# ---- ROC curves using pROC ----
png("xgb_roc_holdout.png", width = 1400, height = 500, res = 150)
par(mfrow = c(1,3), mar = c(4,4,2,1))
for (tg in targets) {
  tmp <- holdout_long %>% dplyr::filter(Target == tg)
  if (nrow(tmp) > 0 && length(unique(tmp$truth)) > 1) {
    roc_obj <- pROC::roc(response = tmp$truth, predictor = tmp$prob, quiet = TRUE)
    plot(roc_obj, main = paste("XGB ROC –", tg))
    legend("bottomright",
           legend = sprintf("AUC = %.3f", pROC::auc(roc_obj)),
           bty = "n")
  } else {
    plot(0, 0, type = "n",
         xlab = "FPR", ylab = "TPR",
         main = paste("XGB ROC –", tg, "(insufficient variation)"))
  }
}
dev.off()

# ---- Calibration plots ----
if (nrow(holdout_long) > 0) {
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
    labs(title = "XGB – Calibration (holdout)",
         x = "Predicted probability", y = "Observed frequency")
}

# ==================================
# Bias–Variance for XGB (bootstrap)
# ==================================
decompose_bv_xgb <- function(target, B = 20) {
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
    res <- fit_predict_xgb(tr_boot, te, target)
    as.numeric(res$prob)
  }
  
  preds_mat <- replicate(B, get_prob_boot())
  if (all(!is.finite(preds_mat))) {
    return(tibble::tibble(
      Target   = target,
      model    = "XGB",
      bias2    = NA_real_,
      variance = NA_real_,
      mse_est  = NA_real_
    ))
  }
  
  mean_pred <- rowMeans(preds_mat, na.rm = TRUE)
  bias2     <- mean((mean_pred - truth)^2, na.rm = TRUE)
  variance  <- mean(apply(preds_mat, 1, var), na.rm = TRUE)
  
  tibble::tibble(
    Target   = target,
    model    = "XGB",
    bias2    = bias2,
    variance = variance,
    mse_est  = bias2 + variance
  )
}

bv_xgb <- purrr::map_dfr(targets, decompose_bv_xgb)
readr::write_csv(bv_xgb, "xgb_bias_variance.csv")
print(bv_xgb)
