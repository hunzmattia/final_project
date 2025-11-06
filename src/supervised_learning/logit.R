# --- Logistic Regression Models for Multiple Target Variables --- #
source("~/University/2nd_year/1Q/ML/final_project/src/supervised_learning/data_prep.R")

# =================================
# Logistic Regression wrapper 
# =================================
fit_predict_logit <- function(train, test, target) {
  f <- as.formula(paste(target, "~ ."))
  mod <- glm(f, data = train, family = binomial())
  prob <- as.numeric(predict(mod, newdata = test, type = "response"))
  list(prob = prob, model = mod)
}

# store results in lists
cv_results_list      <- list()
holdout_results_list <- list()
holdout_preds_list   <- list()
logit_coefs_list     <- list()

# main loop over targets
for (target in targets) {
  cat("\n============================\nLogit – Target:", target, "\n============================\n")
  
  # restrict to predictors + this target
  cols_to_keep <- intersect(c(target, predictors), names(train_ext))
  df_tr <- train_ext[, cols_to_keep, drop = FALSE]
  df_te <- test_ext[,  cols_to_keep, drop = FALSE]
  
  df_tr[[target]] <- factor(df_tr[[target]], levels = c(0,1))
  df_te[[target]] <- factor(df_te[[target]], levels = c(0,1))
  
  # =================================
  # Internal 5-fold CV
  # =================================
  set.seed(42)
  folds <- caret::createFolds(df_tr[[target]], k = 5,
                              list = TRUE, returnTrain = FALSE)
  fold_metrics <- tibble()
  
  # loop over folds
  for (i in seq_along(folds)) {
    test_idx  <- folds[[i]]
    train_cv  <- df_tr[-test_idx, , drop = FALSE]
    test_cv   <- df_tr[ test_idx, , drop = FALSE]
    
    truth_cv <- as.numeric(as.character(test_cv[[target]]))
    logit_res <- fit_predict_logit(train_cv, test_cv, target)
    
    m_logit <- metric_block(truth_cv, logit_res$prob) %>%
      mutate(model = "Logit", fold = i)
    
    fold_metrics <- bind_rows(fold_metrics, m_logit)
  }
  
  # summary of computed CV metrics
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
  
  cat("\n--- Logit 5-fold CV results (train 80%) for", target, "---\n")
  print(cv_summary)
  cv_results_list[[target]] <- cv_summary
  
  # =================================
  # Fit on full train & evaluate holdout 
  # =================================
  truth_te <- as.numeric(as.character(df_te[[target]]))
  logit_full <- fit_predict_logit(df_tr, df_te, target)
  
  # Store holdout probs
  holdout_preds_list[[target]] <- tibble(
    Target = target,
    truth  = truth_te,
    Logit  = logit_full$prob
  )
  
  holdout_tbl <- metric_block(truth_te, logit_full$prob) %>%
    dplyr::mutate(model = "Logit", Target = target) %>%
    dplyr::select(Target, model, threshold,
                  roc_auc, pr_auc, acc, f1, log_loss, brier, mse)
  
  cat("\n--- Logit External 20% holdout results for", target, "---\n")
  print(holdout_tbl)
  holdout_results_list[[target]] <- holdout_tbl
  
  # =================================
  # Coefficients (odds ratios) 
  # =================================
  logit_full_model <- logit_full$model
  
  coefs <- broom::tidy(logit_full_model) %>%
    dplyr::filter(term != "(Intercept)") %>%
    dplyr::mutate(
      abs_est   = abs(estimate),
      odds_ratio = exp(estimate)
    ) %>%
    dplyr::arrange(dplyr::desc(abs_est)) %>%
    dplyr::mutate(Target = target)
  
  # store full coefficients, we can slice later for plotting
  logit_coefs_list[[target]] <- coefs
  
  cat("\nTop 10 logistic coefficients (by |beta|) for ", target, ":\n", sep = "")
  print(
    coefs %>%
      dplyr::slice(1:10) %>%
      dplyr::select(Target, term, estimate, odds_ratio, std.error, statistic, p.value)
  )
}

# ==================================
# Combine results across targets
# ==================================
cv_results_all      <- bind_rows(cv_results_list)
holdout_results_all <- bind_rows(holdout_results_list)
holdout_preds_all   <- bind_rows(holdout_preds_list)
logit_coefs_all     <- bind_rows(logit_coefs_list)

readr::write_csv(cv_results_all,      "logit_cv_results.csv")
readr::write_csv(holdout_results_all, "logit_holdout_results.csv")
readr::write_csv(logit_coefs_all,     "logit_coefficients_full.csv")

# ==================================
# Plots - CV metrics
# ==================================
ggplot(cv_results_all, aes(x = Target, y = ROC_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "Logit – 5-fold CV ROC-AUC by Target",
       x = "Target outcome", y = "Mean ROC-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = PR_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "Logit – 5-fold CV PR-AUC by Target",
       x = "Target outcome", y = "Mean PR-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = LOG_LOSS, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "Logit – 5-fold CV Log-Loss (lower = better)",
       x = "Target outcome", y = "Mean Log-Loss") +
  theme_minimal()

# ==================================
# Plots - Coefficients / odds ratios
# ==================================
# Take top 20 by |beta| per target
logit_coefs_top20 <- logit_coefs_all %>%
  dplyr::group_by(Target) %>%
  dplyr::slice_max(order_by = abs_est, n = 20, with_ties = FALSE) %>%
  dplyr::ungroup()

ggplot(logit_coefs_top20,
       aes(x = reorder(term, abs_est), y = odds_ratio)) +
  geom_col() +
  coord_flip() +
  facet_wrap(~ Target, scales = "free_y") +
  labs(title = "Logit – Top 20 coefficients by |beta|",
       x = "Predictor", y = "Odds ratio (exp(beta))") +
  theme_minimal()

# ==================================
# Holdout PR curves, ROC curves, calibration
# ==================================
holdout_long <- holdout_preds_all %>%
  tidyr::pivot_longer(cols = "Logit", names_to = "model", values_to = "prob") %>%
  dplyr::mutate(truth_fac = factor(truth, levels = c(0,1)))

# ---- Precision–Recall curves ----
pr_curves <- holdout_long %>%
  dplyr::group_by(Target) %>%
  dplyr::summarise(
    curve = list(
      yardstick::pr_curve(
        tibble(truth = truth_fac, prob = prob),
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
  labs(title = "Logit – Precision–Recall curves (holdout)",
       x = "Recall", y = "Precision")

# ---- ROC curves using pROC ----
png("logit_roc_holdout.png", width = 1400, height = 500, res = 150)
par(mfrow = c(1,3), mar = c(4,4,2,1))
for (tg in targets) {
  tmp <- holdout_long %>% dplyr::filter(Target == tg)
  roc_obj <- pROC::roc(response = tmp$truth, predictor = tmp$prob, quiet = TRUE)
  plot(roc_obj, main = paste("Logit ROC –", tg))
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
  labs(title = "Logit – Calibration (holdout)",
       x = "Predicted probability", y = "Observed frequency")

# ==================================
# Bias–Variance for Logit (bootstrap)
# ==================================
decompose_bv_logit <- function(target, B = 30) {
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
    res <- fit_predict_logit(tr_boot, te, target)
    as.numeric(res$prob)
  }
  
  preds_mat <- replicate(B, get_prob_boot())
  mean_pred <- rowMeans(preds_mat, na.rm = TRUE)
  bias2     <- mean((mean_pred - truth)^2, na.rm = TRUE)
  variance  <- mean(apply(preds_mat, 1, var), na.rm = TRUE)
  
  tibble(
    Target   = target,
    model    = "Logit",
    bias2    = bias2,
    variance = variance,
    mse_est  = bias2 + variance
  )
}

bv_logit <- purrr::map_dfr(targets, decompose_bv_logit)
readr::write_csv(bv_logit, "logit_bias_variance.csv")
print(bv_logit)