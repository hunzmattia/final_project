# --- data.prep.R --- #
# Data loading and preprocessing for ML final project
# This file serves as the baseline data prep for all models
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(tibble)
  library(readr)
  library(yardstick)
  library(rsample)
  library(caret)
  library(mgcv)
  library(MASS)
  library(ranger)
  library(xgboost)
  library(pROC)
  library(broom)
  library(ggplot2)
}) # Necessary packages for data prep and feature engineering

set.seed(42) # random seed for reproducibility
options(yardstick.event_first = "second")  # "1" = positive class

# ---- unified metric block: same for ALL models ----
metric_block <- function(truth, prob) {
  # truth: 0/1 numeric or factor
  # prob: predicted P(Y=1)
  truth_fac <- factor(truth, levels = c(0, 1))
  truth_num <- as.numeric(as.character(truth_fac))  # 0/1
  
  # degenerate cases
  if (length(unique(truth_num[is.finite(truth_num)])) < 2 || all(is.na(prob))) {
    return(tibble::tibble(
      threshold = NA_real_,
      roc_auc   = NA_real_,
      pr_auc    = NA_real_,
      acc       = NA_real_,
      f1        = NA_real_,
      log_loss  = NA_real_,
      brier     = NA_real_,
      mse       = NA_real_
    ))
  }
  
  # ROC & PR
  roc_auc <- yardstick::roc_auc_vec(truth_fac, prob, event_level = "second")
  pr_auc  <- yardstick::pr_auc_vec(truth_fac, prob, event_level = "second")
  
  # Log-loss, Brier, MSE
  eps <- 1e-15
  p   <- pmin(pmax(prob, eps), 1 - eps)
  log_loss <- -mean(truth_num * log(p) + (1 - truth_num) * log(1 - p))
  brier    <- mean((p - truth_num)^2)
  mse      <- mean((prob - truth_num)^2)
  
  # Threshold using roc_curve()
  roc_df <- tibble::tibble(truth = truth_fac, prob = prob)
  rc <- yardstick::roc_curve(roc_df, truth, prob, event_level = "second")
  thr <- rc$.threshold[which.max(rc$sensitivity + rc$specificity - 1)]
  pred <- as.integer(prob >= thr)
  
  acc <- yardstick::accuracy_vec(truth_fac, factor(pred, levels = c(0,1))) # accuracy
  f1  <- yardstick::f_meas_vec(truth_fac, factor(pred, levels = c(0,1)), 
                               event_level = "second") # F_1 score
  
  # Return a table with all metrics
  tibble::tibble(
    threshold = as.numeric(thr),
    roc_auc   = as.numeric(roc_auc),
    pr_auc    = as.numeric(pr_auc),
    acc       = as.numeric(acc),
    f1        = as.numeric(f1),
    log_loss  = as.numeric(log_loss),
    brier     = as.numeric(brier),
    mse       = as.numeric(mse)
  )
}

# =================================
# DATA LOADING + PREPROCESSING
# =================================
DATA_PATH <- "~/University/2nd_year/1Q/ML/final_project/data/dataset.csv" # Local path to dataset (change if reproducing results)
raw <- read.csv(DATA_PATH, sep = ";", stringsAsFactors = FALSE, check.names = TRUE)

# Keep only selected variables
keep <- c("q1","q2","q3","q6","q10","q15","q16","q17","q22","q23","q24","q25",
          "q27","q28","q29","q30","q32","q33","q34","q35","q38","q39","q40",
          "q41","q42","q43","q44","q45","q46","q49","q51","q52","q53",
          "q56","q57","q58","q61","q62","q66","q67","q68")

stopifnot(all(keep %in% names(raw)))

df <- raw[, keep]

# Robust target recode from raw (handles "0 days", "0 times", etc.)
make_binary <- function(x, zero_codes = c(1, 0, "0", "0 ", "0days", "0 days",
                                          "0 day", "0 times", "0 time",
                                          "None", "No")) {
  xc <- trimws(as.character(x))
  as.integer(!(xc %in% as.character(zero_codes)))
}

# Everything to numeric once (for predictors)
df <- df %>%
  mutate(across(everything(), ~ suppressWarnings(as.numeric(.x))))

# Helper for binary recodes
rebin <- function(x, one_is) ifelse(x == one_is, 1L, 0L)

# Predictor recodes
df$q2  <- rebin(df$q2, 1)
df$q6  <- (df$q6 != 1L) * 1L
df$q10 <- (df$q10 != 1L) * 1L
df$q16 <- (df$q16 != 1L) * 1L
df$q17 <- (df$q17 != 1L) * 1L
df$q24 <- rebin(df$q24, 1)
df$q27 <- rebin(df$q27, 4)
df$q28 <- (df$q28 != 1L) * 1L
df$q30 <- (df$q30 != 1L) * 1L
df$q33 <- (df$q33 != 1L) * 1L
df$q39 <- (df$q39 != 1L) * 1L
df$q41 <- (df$q41 != 1L) * 1L
df$q43 <- (df$q43 != 1L) * 1L
df$q44 <- rebin(df$q44, 1)
df$q53 <- (df$q53 != 1L) * 1L
df$q66 <- rebin(df$q66, 1)
df$q67 <- rebin(df$q67, 1)
df$q68 <- rebin(df$q68, 1)

# Targets: robust binary from RAW
df$q29 <- make_binary(raw$q29)
df$q35 <- make_binary(raw$q35)
df$q42 <- make_binary(raw$q42)

targets <- c("q29", "q35", "q42")
stopifnot(all(targets %in% names(df)))

# Remove missing and cast targets to factor 0/1
df <- df %>% tidyr::drop_na()
df <- df %>%
  mutate(across(all_of(targets), ~ factor(.x, levels = c(0,1))))

# combo for stratification in split
df$y_combo <- interaction(df$q29, df$q35, df$q42, drop = TRUE)

# =========================
# 80/20 EXTERNAL SPLIT
# =========================
set.seed(42)
split_ext <- rsample::initial_split(df, prop = 0.80, strata = y_combo)
train_ext <- rsample::training(split_ext) %>% dplyr::select(-y_combo)
test_ext  <- rsample::testing(split_ext)  %>% dplyr::select(-y_combo)

cat("\n--- Test class balance (external 20%) ---\n")
for (y in targets) {
  cat("\n", y, ":\n", sep = "")
  print(table(test_ext[[y]]))
}

# Predictor names used for all models
predictors <- setdiff(names(train_ext), targets)
