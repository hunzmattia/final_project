# --- NN.R -> Feedforward Neural Net --- #

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(tibble)
  library(readr)
  library(ggplot2)
  library(yardstick)
  library(pROC)
  library(caret)
  library(purrr)
  library(nnet)
})

# Common data preprocessing: metric_block, train_ext, test_ext, targets, predictors
source("~/University/2nd_year/1Q/ML/final_project/src/supervised_learning/data_prep.R")

set.seed(42)

# -------- MLP wrapper using nnet --------
fit_predict_mlp <- function(train, test, target,
                            size = 20,      # number of hidden units
                            decay = 1e-4,   # L2 regularization
                            maxit = 200) {  # max iterations
  xvars <- setdiff(names(train), target)
  
  X_train <- as.matrix(train[, xvars, drop = FALSE])
  X_test  <- as.matrix(test[,  xvars, drop = FALSE])
  y_train <- as.numeric(as.character(train[[target]]))  # 0/1
  
  # centre/scale predictors
  mu <- apply(X_train, 2, mean)
  sd <- apply(X_train, 2, sd)
  sd[sd == 0] <- 1
  
  X_train_cs <- scale(X_train, center = mu, scale = sd)
  X_test_cs  <- scale(X_test,  center = mu, scale = sd)
  
  # nnet: binary classification with logistic output via entropy = TRUE
  # y in [0,1], linout = FALSE, softmax = FALSE
  mod <- nnet::nnet(
    x = X_train_cs,
    y = y_train,
    size = size,
    decay = decay,
    maxit = maxit,
    linout = FALSE,
    entropy = TRUE,
    softmax = FALSE,
    trace = FALSE
  )
  
  prob <- as.numeric(predict(mod, X_test_cs, type = "raw"))
  
  list(prob = prob,
       model = mod,
       mu = mu,
       sd = sd,
       xvars = xvars)
}

cv_results_list      <- list()
holdout_results_list <- list()
holdout_preds_list   <- list()

cat("\n--- Test class balance (external 20%) ---\n")
for (y in targets) {
  cat("\n", y, ":\n", sep = "")
  print(table(test_ext[[y]]))
}

for (target in targets) {
  cat("\n============================\nMLP (nnet) – Target:", target, "\n============================\n")
  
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
    cat("  Fold", i, "...\n")
    test_idx  <- folds[[i]]
    train_cv  <- df_tr[-test_idx, , drop = FALSE]
    test_cv   <- df_tr[ test_idx, , drop = FALSE]
    
    truth_cv <- as.numeric(as.character(test_cv[[target]]))
    mlp_res  <- fit_predict_mlp(train_cv, test_cv, target,
                                size = 20,
                                decay = 1e-4,
                                maxit = 200)
    
    m_mlp <- metric_block(truth_cv, mlp_res$prob) %>%
      mutate(model = "MLP_nnet", fold = i)
    
    fold_metrics <- bind_rows(fold_metrics, m_mlp)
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
  )

cv_summary$Target <- target
cv_summary <- cv_summary[, c("Target", "model", "ROC_AUC", "PR_AUC",
                             "ACC", "F1", "LOG_LOSS", "BRIER", "MSE")]


  
  cat("\n--- MLP (nnet) 5-fold CV results (train 80%) for", target, "---\n")
  print(cv_summary)
  cv_results_list[[target]] <- cv_summary
  
  # -------------------- Fit on full train & evaluate holdout --------------------
  truth_te <- as.numeric(as.character(df_te[[target]]))
  mlp_full <- fit_predict_mlp(df_tr, df_te, target,
                              size = 20,
                              decay = 1e-4,
                              maxit = 250)
  
  holdout_preds_list[[target]] <- tibble(
    Target = target,
    truth  = truth_te,
    MLP    = mlp_full$prob
  )
  
holdout_tbl <- metric_block(truth_te, mlp_full$prob) %>%
  mutate(model = "MLP_nnet", Target = target)

holdout_tbl <- holdout_tbl[, c("Target", "model", "threshold",
                               "roc_auc", "pr_auc", "acc", "f1",
                               "log_loss", "brier", "mse")]

  
  cat("\n--- MLP (nnet) External 20% holdout results for", target, "---\n")
  print(holdout_tbl)
  holdout_results_list[[target]] <- holdout_tbl
}

# ==================================
# Combine results across targets
# ==================================
cv_results_all      <- bind_rows(cv_results_list)
holdout_results_all <- bind_rows(holdout_results_list)
holdout_preds_all   <- bind_rows(holdout_preds_list)

readr::write_csv(cv_results_all,      "mlp_nnet_cv_results.csv")
readr::write_csv(holdout_results_all, "mlp_nnet_holdout_results.csv")

# ==================================
# Plots - CV metrics
# ==================================
ggplot(cv_results_all, aes(x = Target, y = ROC_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "MLP (nnet) – 5-fold CV ROC-AUC by Target",
       x = "Target outcome", y = "Mean ROC-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = PR_AUC, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "MLP (nnet) – 5-fold CV PR-AUC by Target",
       x = "Target outcome", y = "Mean PR-AUC") +
  theme_minimal()

ggplot(cv_results_all, aes(x = Target, y = LOG_LOSS, fill = Target)) +
  geom_col() +
  facet_wrap(~ model) +
  labs(title = "MLP (nnet) – 5-fold CV Log-Loss (lower = better)",
       x = "Target outcome", y = "Mean Log-Loss") +
  theme_minimal()

# ==================================
# Holdout PR curves, ROC curves, calibration
# ==================================
holdout_long <- holdout_preds_all %>%
  tidyr::pivot_longer(cols = "MLP", names_to = "model", values_to = "prob") %>%
  dplyr::mutate(truth_fac = factor(truth, levels = c(0,1))) %>%
  dplyr::filter(is.finite(prob))

# ---- Precision–Recall curves ----
if (nrow(holdout_long) > 0) {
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
    labs(title = "MLP (nnet) – Precision–Recall curves (holdout)",
         x = "Recall", y = "Precision")
}

# ---- ROC curves using pROC ----
png("mlp_nnet_roc_holdout.png", width = 1400, height = 500, res = 150)
par(mfrow = c(1,3), mar = c(4,4,2,1))
for (tg in targets) {
  tmp <- holdout_long %>% dplyr::filter(Target == tg)
  if (nrow(tmp) > 0 && length(unique(tmp$truth)) > 1) {
    roc_obj <- pROC::roc(response = tmp$truth, predictor = tmp$prob, quiet = TRUE)
    plot(roc_obj, main = paste("MLP (nnet) ROC –", tg))
    legend("bottomright",
           legend = sprintf("AUC = %.3f", pROC::auc(roc_obj)),
           bty = "n")
  } else {
    plot(0, 0, type = "n",
         xlab = "FPR", ylab = "TPR",
         main = paste("MLP (nnet) ROC –", tg, "(insufficient variation)"))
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
    labs(title = "MLP (nnet) – Calibration (holdout)",
         x = "Predicted probability", y = "Observed frequency")
}

# ==================================
# Bias–Variance for MLP (bootstrap)
# ==================================
decompose_bv_mlp <- function(target, B = 10) {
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
    res <- fit_predict_mlp(tr_boot, te, target,
                           size = 20,
                           decay = 1e-4,
                           maxit = 150)
    as.numeric(res$prob)
  }
  
  preds_mat <- replicate(B, get_prob_boot())
  if (all(!is.finite(preds_mat))) {
    return(tibble(
      Target   = target,
      model    = "MLP_nnet",
      bias2    = NA_real_,
      variance = NA_real_,
      mse_est  = NA_real_
    ))
  }
  
  mean_pred <- rowMeans(preds_mat, na.rm = TRUE)
  bias2     <- mean((mean_pred - truth)^2, na.rm = TRUE)
  variance  <- mean(apply(preds_mat, 1, var), na.rm = TRUE)
  
  tibble(
    Target   = target,
    model    = "MLP_nnet",
    bias2    = bias2,
    variance = variance,
    mse_est  = bias2 + variance
  )
}

bv_mlp <- purrr::map_dfr(targets, decompose_bv_mlp)
readr::write_csv(bv_mlp, "mlp_nnet_bias_variance.csv")
print(bv_mlp)
