# ================================================
# ML Final Project, Dimension reduction pipeline
# ================================================

library(ggplot2)
library(dplyr)
library(reshape2)      # for melting correlation matrix
library(factoextra)    # for PCA visualisations
library(corrplot)      # for correlation matrix plotting

# 1. Read & select variables
data <- read.csv("~/University/2nd_year/1Q/ML/final_project/data/dataset.csv",
                 sep = ";")

vars_keep <- c("q1","q2","q3","q6","q10","q15","q16","q17","q22","q23","q24","q25",
               "q27","q28","q29","q30","q32","q33","q34","q35","q38","q39","q40",
               "q41","q43","q44","q45","q46","q49","q51","q52","q53","q56","q57",
               "q58","q61","q62","q66","q67","q68")
data_1 <- data[ , (names(data) %in% vars_keep) ]

# 2. Recode binary variables
data_1$q2  <- ifelse(data_1$q2 == 1, 1, 0)
data_1$q6  <- ifelse(data_1$q6 == 1, 0, 1)
data_1$q10 <- ifelse(data_1$q10 == 1, 0, 1)
data_1$q16 <- ifelse(data_1$q16 == 1, 0, 1)
data_1$q17 <- ifelse(data_1$q17 == 1, 0, 1)
data_1$q24 <- ifelse(data_1$q24 == 1, 1, 0)
data_1$q27 <- ifelse(data_1$q27 == 4, 1, 0)
data_1$q28 <- ifelse(data_1$q28 == 1, 0, 1)
data_1$q29 <- ifelse(data_1$q29 == 1, 0, 1)
data_1$q30 <- ifelse(data_1$q30 == 1, 0, 1)
data_1$q33 <- ifelse(data_1$q33 == 1, 0, 1)
data_1$q35 <- ifelse(data_1$q35 == 1, 0, 1)
data_1$q39 <- ifelse(data_1$q39 == 1, 0, 1)
data_1$q41 <- ifelse(data_1$q41 == 1, 0, 1)
data_1$q43 <- ifelse(data_1$q43 == 1, 0, 1)
data_1$q44 <- ifelse(data_1$q44 == 1, 1, 0)
data_1$q53 <- ifelse(data_1$q53 == 1, 0, 1)
data_1$q66 <- ifelse(data_1$q66 == 1, 1, 0)
data_1$q67 <- ifelse(data_1$q67 == 1, 1, 0)
data_1$q68 <- ifelse(data_1$q68 == 1, 1, 0)

# 3. Remove missing values (or we could impute)
data_2 <- na.omit(data_1)
cat("Observations after na.omit:", nrow(data_2), " — proportion of original:",
    round(nrow(data_2)/nrow(data_1)*100,2), "%\n")

# 4. Compute correlation matrix
cor_mat <- cor(data_2)
# Visualise correlation matrix
corrplot(cor_mat, method = "color", type = "upper",
         tl.col = "black", tl.srt = 45,
         addCoef.col = "black", number.cex = 0.6,
         diag = FALSE,
         title = "Correlation matrix of selected variables")

which(abs(cor_mat) > 0.8 & abs(cor_mat) < 1, arr.ind = TRUE)

# visualise as heat‐map
melted_cor <- melt(cor_mat)
ggplot(melted_cor, aes(Var1, Var2, fill = value)) +
  geom_tile() +
  scale_fill_gradient2(low = "blue", high = "red", mid = "white",
                       midpoint = 0, limit = c(-1,1), space = "Lab",
                       name="Correlation") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, vjust = 1,
                                   size = 8, hjust = 1)) +
  coord_fixed() +
  labs(title="Heatmap of correlations")

# Drop variable 23 & 26 (positional indices) 
drop_idx <- c(23, 26)
stopifnot(max(drop_idx) <= ncol(data_2))

dropped_names <- names(data_2)[drop_idx]
cat("Excluding vars by index:",
    paste0(drop_idx, ":", dropped_names, collapse = ", "), "\n")

# overwrite data_2 so the rest of the script (PCA, plots) requires no edits
data_2 <- data_2[, -drop_idx, drop = FALSE]

# 5. Scale the data (important for PCA)
data_scaled <- scale(data_2)

# 6. Run PCA
pca_res <- prcomp(data_scaled, center = TRUE, scale. = TRUE)

# 7. Scree / Elbow plot to decide how many PCs
fviz_eig(pca_res, addlabels = TRUE, ncp = 10) +
  ggtitle("Scree plot / Elbow plot of PCA") +
  theme_minimal()

# 8. Component (variable‐loading) analysis
# 8a. Variable contributions to PC1 & PC2
fviz_pca_var(pca_res, col.var = "contrib",
             gradient.cols = c("violet","lightgreen","yellow"),
             repel = TRUE) +
  ggtitle("Variable contributions to PCs")

# 8b. Print loadings for first say 10 PCs
loadings <- pca_res$rotation[,1:10]
print(round(loadings,3))

# 9. Correlation‐quality measures plot (component correlations with variables or communalities)
# The tutorial shows e.g., the quality of representation of variables on the factor map
fviz_pca_var(pca_res, col.var="cos2",
             gradient.cols = c("lightblue","blue","navy"),
             repel = TRUE) +
  ggtitle("Quality of variable representation (cos2) on PCs") +
  theme_minimal()

# 10. Create reduced dataset of PCs for further modelling
# Choose k PCs based on cumulative variance or elbow rule
cumvar <- cumsum(pca_res$sdev^2 / sum(pca_res$sdev^2))
print(cumvar[1:20])  # see how many to take

k <- which(cumvar >= 0.80)[1]  # e.g. first PC count that reaches 80%
cat("Choosing k =", k, "components (>=80% variance)\n")

data_pcs <- as.data.frame(pca_res$x[,1:k])
# Combine with other metadata if needed

