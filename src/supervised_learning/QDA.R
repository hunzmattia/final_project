# --- QDA.R -> Quadratic Discriminant Analysis --- #
source("~/University/2nd_year/1Q/ML/final_project/src/supervised_learning/data_prep.R") # common data prep script is called

# -------- PCA-regularised QDA wrapper --------
fit_predict_qda <- function(train, test, target) {
  y_tr <- factor(train[[target]], levels = c(0,1))
  cls_counts <- table(y_tr)
  if (any(cls_counts < 2)) {
    message("QDA skipped: class with <2 samples in training fold for ", target)
    return(list(prob = rep(NA_real_, nrow(test)), model = NULL))
  }
  
  xvars <- setdiff(names(train), target)
  x_train <- train[, xvars, drop = FALSE]
  x_test  <- test[,  xvars, drop = FALSE]
  
  # numeric predictors only
  is_num <- vapply(x_train, is.numeric, logical(1))
  x_train <- x_train[, is_num, drop = FALSE]
  x_test  <- x_test[,  is_num, drop = FALSE]
  if (ncol(x_train) == 0) {
    message("QDA skipped: no numeric predictors left for ", target)
    return(list(prob = rep(NA_real_, nrow(test)), model = NULL))
  }
  
  # drop near-constant columns
  nzv <- sapply(x_train, function(v) length(unique(v)) > 1)
  x_train <- x_train[, nzv, drop = FALSE]
  x_test  <- x_test[,  nzv, drop = FALSE]
  if (ncol(x_train) == 0) {
    message("QDA skipped: all numeric predictors are constant for ", target)
    return(list(prob = rep(NA_real_, nrow(test)), model = NULL))
  }
  
  # centre/scale
  mu  <- sapply(x_train, mean)
  sdv <- sapply(x_train, sd); sdv[sdv == 0] <- 1
  x_train_cs <- sweep(sweep(x_train, 2, mu, "-"), 2, sdv, "/")
  x_test_cs  <- sweep(sweep(x_test,  2, mu, "-"), 2, sdv, "/")
  
  # PCA - keep <= 95% var, but also <= min(class_size)-1 and <= ncol
  pca <- prcomp(x_train_cs, center = FALSE, scale. = FALSE)
  var_expl <- cumsum(pca$sdev^2) / sum(pca$sdev^2)
  k95 <- which(var_expl >= 0.95)[1]
  kmax_by_class <- max(1, min(cls_counts) - 1)
  k <- max(1, min(k95, kmax_by_class, ncol(pca$x)))
  
  z_train <- as.data.frame(pca$x[, 1:k, drop = FALSE])
  z_test  <- as.data.frame(predict(pca, newdata = x_test_cs)[, 1:k, drop = FALSE])
  
  df_train <- data.frame(z_train, .y = y_tr)
  df_test  <- data.frame(z_test)
  
  res <- tryCatch({
    mod <- MASS::qda(.y ~ ., data = df_train)
    pred <- predict(mod, newdata = df_test)
    prob <- if (!is.null(pred$posterior)) as.numeric(pred$posterior[, "1"])
            else rep(NA_real_, nrow(test))
    list(prob = prob, model = mod)
  }, error = function(e) {
    message("QDA failed after PCA for ", target, ": ", e$message)
    list(prob = rep(NA_real_, nrow(test)), model = NULL)
  })
  
  res
}

cv_results_list      <- list()
holdout_results_list <- list()
holdout_preds_list   <- list()

for (target in targets) {
  cat("\n============================\nQDA – Target:", target, "\n============================\n")
  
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
    qda_res  <- fit_predict_qda(train_cv, test_cv, target)
    
    m_qda <- metric_block(truth_cv, qda_res$prob) %>%
      dplyr::mutate(model = "QDA", fold = i)
    
    fold_metrics <- dplyr::bind_rows(fold_metrics, m_qda)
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
  
  cat("\n--- QDA 5-fold CV results (train 80%) for", target, "---\n")
  print(cv_summary)
  cv_results_list[[target]] <- cv_summary
  
  # -------------------- Fit on full train & evaluate holdout --------------------
  truth_te <- as.numeric(as.character(df_te[[target]]))
  qda_full <- fit_predict_qda(df_tr, df_te, target)
  
  # Store holdout probs
  holdout_preds_list[[target]] <- tibble::tibble(
    Target = target,
    truth  = truth_te,
    QDA    = qda_full$prob
  )
  
  holdout_tbl <- metric_block(truth_te, qda_full$prob) %>%
    dplyr::mutate(model = "QDA", Target = target) %>%
    dplyr::select(Target, model, threshold,
                  roc_auc, pr_auc, acc, f1, log_loss, brier, mse)
  
  cat("\n--- QDA External 20% holdout results for", target, "---\n")
  print(holdout_tbl)
  holdout_results_list[[target]] <- holdout_tbl
}

# ==================================
# Combine results across targets
# ==================================
cv_results_all      <- dplyr::bind_rows(cv_results_list)
holdout_results_all <- dplyr::bind_rows(holdout_results_list)
holdout_preds_all   <- dplyr::bind_rows(holdout_preds_list)

readr::write_csv(cv_results_all,      "qda_cv_results.csv")
readr::write_csv(holdout_results_all, "qda_holdout_results.csv")

# ==================================
# Plots - CV metrics
# ==================================
ggplot(cv_results_all, aes(x = Target, y = ROC_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "QDA – 5-fold CV ROC-AUC by Target",
       x = "Target outcome", y = "Mean ROC-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = PR_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "QDA – 5-fold CV PR-AUC by Target",
       x = "Target outcome", y = "Mean PR-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = LOG_LOSS, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "QDA – 5-fold CV Log-Loss (lower = better)",
       x = "Target outcome", y = "Mean Log-Loss") +
  theme_minimal()

# ==================================
# Holdout PR curves, ROC curves, calibration
# ==================================
holdout_long <- holdout_preds_all %>%
  tidyr::pivot_longer(cols = "QDA", names_to = "model", values_to = "prob") %>%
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
    labs(title = "QDA – Precision–Recall curves (holdout)",
         x = "Recall", y = "Precision")
}

# ---- ROC curves using pROC ----
png("qda_roc_holdout.png", width = 1400, height = 500, res = 150)
par(mfrow = c(1,3), mar = c(4,4,2,1))
for (tg in targets) {
  tmp <- holdout_long %>% dplyr::filter(Target == tg)
  if (nrow(tmp) > 0 && length(unique(tmp$truth)) > 1) {
    roc_obj <- pROC::roc(response = tmp$truth, predictor = tmp$prob, quiet = TRUE)
    plot(roc_obj, main = paste("QDA ROC –", tg))
    legend("bottomright",
           legend = sprintf("AUC = %.3f", pROC::auc(roc_obj)),
           bty = "n")
  } else {
    plot(0, 0, type = "n",
         xlab = "FPR", ylab = "TPR",
         main = paste("QDA ROC –", tg, "(insufficient variation)"))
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
    labs(title = "QDA – Calibration (holdout)",
         x = "Predicted probability", y = "Observed frequency")
}

# ==================================
# Bias–Variance for QDA (bootstrap)
# ==================================
decompose_bv_qda <- function(target, B = 20) {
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
    res <- fit_predict_qda(tr_boot, te, target)
    as.numeric(res$prob)
  }
  
  preds_mat <- replicate(B, get_prob_boot())
  if (all(!is.finite(preds_mat))) {
    return(tibble::tibble(
      Target   = target,
      model    = "QDA",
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
    model    = "QDA",
    bias2    = bias2,
    variance = variance,
    mse_est  = bias2 + variance
  )
}

bv_qda <- purrr::map_dfr(targets, decompose_bv_qda)
readr::write_csv(bv_qda, "qda_bias_variance.csv")
print(bv_qda)
