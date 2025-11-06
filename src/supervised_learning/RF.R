# --- rf_model.R --- #
source("~/University/2nd_year/1Q/ML/final_project/src/supervised_learning/data_prep.R") # common data prep script is called

# -------- Random Forest model wrapper --------
fit_predict_rf <- function(train, test, target) {
  xvars <- setdiff(names(train), target)
  rf <- ranger::ranger(
    x = train[, xvars, drop = FALSE],
    y = factor(train[[target]], levels = c(0,1)),
    num.trees = 400,
    mtry = max(1L, floor(sqrt(length(xvars)))),
    min.node.size = 5,
    sample.fraction = 0.7,
    probability = TRUE,
    importance = "impurity",
    num.threads = max(1, parallel::detectCores() - 1),
    seed = 42
  )
  pr <- predict(rf, test[, xvars, drop = FALSE])$predictions[, "1"]
  list(prob = as.numeric(pr), model = rf)
}

cv_results_list    <- list()
holdout_results    <- list()
holdout_preds_list <- list()
rf_importance_list <- list()

for (target in targets) {
  cat("\n============================\nRF – Target:", target, "\n============================\n")
  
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
    rf_res   <- fit_predict_rf(train_cv, test_cv, target)
    m_rf     <- metric_block(truth_cv, rf_res$prob) %>%
      mutate(model = "RF", fold = i)
    
    fold_metrics <- bind_rows(fold_metrics, m_rf)
  }
  
  cv_summary <- fold_metrics %>%
    group_by(model) %>%
    summarise(
      ROC_AUC  = mean(roc_auc,   na.rm = TRUE),
      PR_AUC   = mean(pr_auc,    na.rm = TRUE),
      ACC      = mean(acc,       na.rm = TRUE),
      F1       = mean(f1,        na.rm = TRUE),
      LOG_LOSS = mean(log_loss,  na.rm = TRUE),
      BRIER    = mean(brier,     na.rm = TRUE),
      MSE      = mean(mse,       na.rm = TRUE),
      .groups  = "drop"
    ) %>%
    mutate(Target = target) %>%
    dplyr::select(Target, model, ROC_AUC, PR_AUC, ACC, F1, LOG_LOSS, BRIER, MSE)
  
  cat("\n--- RF 5-fold CV results (train 80%) for", target, "---\n")
  print(cv_summary)
  cv_results_list[[target]] <- cv_summary
  
  # -------------------- Fit on full train & evaluate holdout --------------------
  truth_te <- as.numeric(as.character(df_te[[target]]))
  rf_full  <- fit_predict_rf(df_tr, df_te, target)
  
  # Save holdout probs for PR/ROC/calibration
  holdout_preds_list[[target]] <- tibble(
    Target = target,
    truth  = truth_te,
    RF     = rf_full$prob
  )
  
  holdout_tbl <- metric_block(truth_te, rf_full$prob) %>%
    mutate(model = "RF", Target = target) %>%
    dplyr::select(Target, model, threshold,
                  roc_auc, pr_auc, acc, f1, log_loss, brier, mse)
  
  cat("\n--- RF External 20% holdout results for", target, "---\n")
  print(holdout_tbl)
  holdout_results[[target]] <- holdout_tbl
  
  # -------------------- Variable importance snapshot --------------------
  imp <- ranger::importance(rf_full$model)
    rf_importance_list[[target]] <- tibble(
    Target = target,
    variable = names(imp),
    importance = as.numeric(imp)
    ) %>%
    arrange(desc(importance)) %>%
    dplyr::slice(1:20)  
}

# ==================================
# Combine results across targets
# ==================================
cv_results_all      <- bind_rows(cv_results_list)
holdout_results_all <- bind_rows(holdout_results)
holdout_preds_all   <- bind_rows(holdout_preds_list)
rf_importance_all   <- bind_rows(rf_importance_list)

readr::write_csv(cv_results_all,      "rf_cv_results.csv")
readr::write_csv(holdout_results_all, "rf_holdout_results.csv")
readr::write_csv(rf_importance_all,   "rf_importance_top20.csv")

# -------------------- CV bar plots --------------------
ggplot(cv_results_all, aes(x = Target, y = ROC_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "RF – 5-fold CV ROC-AUC by Target",
       x = "Target outcome", y = "Mean ROC-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = PR_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "RF – 5-fold CV PR-AUC by Target",
       x = "Target outcome", y = "Mean PR-AUC") +
  theme_minimal()

# -------------------- Importance plots --------------------
ggplot(rf_importance_all, aes(x = reorder(variable, importance), y = importance)) +
  geom_col() +
  coord_flip() +
  facet_wrap(~ Target, scales = "free_y") +
  labs(title = "RF – Top 20 variable importance per target",
       x = "Variable", y = "Impurity importance") +
  theme_minimal()

# -------------------- Holdout PR & ROC --------------------
# Long format
holdout_long <- holdout_preds_all %>%
  tidyr::pivot_longer(cols = "RF", names_to = "model", values_to = "prob") %>%
  mutate(truth_fac = factor(truth, levels = c(0,1)))

# PR curves
pr_curves <- holdout_long %>%
  group_by(Target, model) %>%
  summarise(
    curve = list(
      yardstick::pr_curve(tibble(truth = truth_fac, prob = prob),
                          truth, prob, event_level = "second")
    ),
    .groups = "drop"
  ) %>%
  tidyr::unnest(curve)

ggplot(pr_curves, aes(x = recall, y = precision)) +
  geom_path() +
  facet_wrap(~ Target, scales = "free") +
  theme_minimal() +
  labs(title = "RF – Precision–Recall curves (holdout)",
       x = "Recall", y = "Precision")

# ROC curves using pROC
png("rf_roc_holdout.png", width = 1400, height = 500, res = 150)
par(mfrow = c(1,3), mar = c(4,4,2,1))
for (tg in targets) {
  tmp <- holdout_long %>% filter(Target == tg)
  roc_obj <- pROC::roc(response = tmp$truth, predictor = tmp$prob, quiet = TRUE)
  plot(roc_obj, main = paste("RF ROC –", tg))
  legend("bottomright",
         legend = sprintf("AUC = %.3f", pROC::auc(roc_obj)),
         bty = "n")
}
dev.off()

# -------------------- Calibration --------------------
calib_bins <- holdout_long %>%
  mutate(bin = cut(prob, breaks = seq(0,1,0.05), include.lowest = TRUE)) %>%
  group_by(Target, bin) %>%
  summarise(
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
  labs(title = "RF – Calibration (holdout)",
       x = "Predicted probability", y = "Observed frequency")

# -------------------- Bias–Variance (approx) --------------------
decompose_bv_rf <- function(target, B = 8) {
  cols_to_keep <- intersect(c(target, predictors), names(train_ext))
  tr <- train_ext[, cols_to_keep, drop = FALSE]
  te <- test_ext[,  cols_to_keep, drop = FALSE]
  tr[[target]] <- factor(tr[[target]], levels = c(0,1))
  te[[target]] <- factor(te[[target]], levels = c(0,1))
  
  truth <- as.numeric(as.character(te[[target]]))
  
  get_prob <- function() {
    res <- fit_predict_rf(tr, te, target)
    as.numeric(res$prob)
  }
  
  preds_mat <- replicate(B, get_prob())
  mean_pred <- rowMeans(preds_mat, na.rm = TRUE)
  bias2     <- mean((mean_pred - truth)^2, na.rm = TRUE)
  variance  <- mean(apply(preds_mat, 1, var), na.rm = TRUE)
  
  tibble(
    Target   = target,
    model    = "RF",
    bias2    = bias2,
    variance = variance,
    mse_est  = bias2 + variance
  )
}

bv_rf <- purrr::map_dfr(targets, decompose_bv_rf)
readr::write_csv(bv_rf, "rf_bias_variance.csv")
print(bv_rf)
