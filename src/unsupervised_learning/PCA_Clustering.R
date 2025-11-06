#ML Final project 
library(reshape2)
library(corrplot)
library(ggplot2)
library(factoextra)
library(hopkins)
library(ClusterR)
library(cluster)
library(dplyr)
library(ClustGeo)
library(clusterCrit)
library(fpc)
library(kableExtra)

#Variable selection
data <- read.csv("C:/Users/User/OneDrive/Pulpit/Introduction to ML/final project/dataset.csv",  sep=";")
View(data)
any(is.na(data)) #There is missing data, which isn't suprising

#Choosing variables
data_1 <- data[, (names(data) %in% c("q1","q2","q3","q6","q10","q15","q16","q17","q22","q23","q24","q25","q27","q28","q29","q30","q32","q33","q34","q35","q38","q39","q40","q41","q42","q43","q44","q45","q46","q49","q51","q52","q53","q56","q57","q58","q61","q62","q66","q67","q68"))]

#These variables make the most sense. Some of the other variables had a lot of missing values or large imbalances in their values, which makes them less useful.
#Variables with “qn” are binary variables created from the “q” variables. I don’t think we need them, so I didn’t include them here.

#This part is about changing the data to make it easier to interprete 
#I turned many of the variables into binary, which means we lost some information 
#Idk if that’s the best way to do it, we can use it, but we don’t have to. It's up to you, let me know what do you think

data_1$q2 <- ifelse(data_1$q2 == 1, 1, 0) #is_male 1-male, 0 female
data_1$q6 <- ifelse(data_1$q6 == 1, 0, 1)
data_1$q10 <- ifelse(data_1$q10 == 1, 0, 1)
data_1$q16 <- ifelse(data_1$q16 == 1, 0, 1)
data_1$q17 <- ifelse(data_1$q17 == 1, 0, 1)
data_1$q24 <- ifelse(data_1$q24 == 1, 1, 0)
data_1$q27 <- ifelse(data_1$q27 == 4, 1, 0) #Do you have many friends?
data_1$q28 <- ifelse(data_1$q28 == 1, 0, 1) #Have you ever smoked ciggarets,
data_1$q29 <- ifelse(data_1$q29 == 1, 0, 1) #Have you smoked ciggarets during last 30 days
data_1$q30 <- ifelse(data_1$q30 == 1, 0, 1) #Have you used any other form of tabacco during last 30 days
data_1$q33 <- ifelse(data_1$q33 == 1, 0, 1) #Does you parents use any form of tabacco?
data_1$q35 <- ifelse(data_1$q35 == 1, 0, 1) #Did you have at least one alcohol drink during last 30 days?
data_1$q39 <- ifelse(data_1$q35 == 1, 0, 1) #Have you get into trouble because of alcohol?
data_1$q41 <- ifelse(data_1$q41 == 1, 0, 1) #Have you used marijuana during your life?
data_1$q42 <- ifelse(data_1$q42 == 1, 0, 1) #Have you used marijuana in the last 30 days?
data_1$q43 <- ifelse(data_1$q43 == 1, 0, 1) #Have you used amphetamines or methamphetamines?
data_1$q44 <- ifelse(data_1$q44 == 1, 1, 0)
data_1$q53 <- ifelse(data_1$q53 == 1, 0, 1) #Have you skipped school during past 30 days?
data_1$q66 <- ifelse(data_1$q66 == 1, 1, 0)
data_1$q67 <- ifelse(data_1$q67 == 1, 1, 0)
data_1$q68 <- ifelse(data_1$q68 == 1, 1, 0)

data_2 <- na.omit(data_1)
nrow(data_2)/nrow(data_1)
#Rn we have around 35k of observations, which is 62% of original dataset. This is ur decision if we use matrix completion to fill N/A

# 3. Remove missing values (or we could impute)
data_2 <- na.omit(data_1)
cat("Observations after na.omit:", nrow(data_2), " — proportion of original:",
    round(nrow(data_2)/nrow(data_1)*100,2), "%\n")
colnames(data_2)
#table with variables 
Explanation = c("How old are you?",
                "1-male, 0-female",
                "In what grade are you?",
                "During the past 30 days, how often did you go hungry because there was not enough food in your home?",
                "During the past 7 days, on how many days did you eat food from a fast food restaurant?",
                "During the past 12 months, how many times were you physically attacked?",
                "During the past 12 months, have you been in a physical fight?",
                "During the past 12 months, have you been seriously injured?",
                "During the past 12 months, have you felt lonely?",
                "During the past 12 months, have you been so worried about something that you could not sleep at night?",
                "During the past 12 months, did you ever seriously consider attempting suicide?",
                "During the past 12 months, did you make a plan about how you would attempt suicide?",
                "Do you have many friends?",
                "Have you ever smoked cigarettes?",
                "Have you smoked cigarettes during the last 30 days?",
                "Have you used any other form of tobacco during the last 30 days?",
                "During the past 7 days, on how many days have people smoked in your presence?",
                "Do your parents use any form of tobacco?",
                "How old were you when you had your first drink of alcohol other than a few sips?",
                "Did you have at least one alcoholic drink during the last 30 days?",
                "During your life, how many times did you drink so much alcohol that you were really drunk?",
                "Have you gotten into trouble because of alcohol?",
                "Have you ever used marijuana?",
                "During the past 30 days, have you ever used marijuana?",
                "Have you ever used amphetamines or methamphetamines?",
                "Have you ever had sexual intercourse?",
                "During your life, with how many people have you had sexual intercourse?",
                "The last time you had sexual intercourse, did you or your partner use any other method of birth control, or any other method to prevent pregnancy?",
                "During this school year, on how many days did you go to physical education (PE) class each week?",
                "During the past 30 days, on how many days did you miss classes or school without permission?",
                "Have you skipped school during the past 30 days?",
                "During the past 30 days, how often did your parents or guardians understand your problems and worries?",
                "During the past 30 days, how often did your parents or guardians really know what you were doing with your free time?",
                "During the past 30 days, how often did your parents or guardians go through your things without your approval?",
                "During the past 7 days, how many times did you eat fruit, such as apples, bananas, oranges, or mandarins?",
                "During the past 7 days, how many times did you eat vegetables, such as lettuce, tomatoes, carrots, or pumpkin?",
                "During the past 12 months, have you ever been bullied on school property?",
                "During the past 12 months, have you ever been bullied when you were not on school property?",
                "During the past 12 months, have you ever been cyberbullied?")
Dictionary <- data.frame(
  variable = colnames(data_2),
  Explenation = Explenation
)
kable(Dictionary, caption = "Dictionary", format = "html") %>%
  kable_styling(bootstrap_options = c("striped", "bordered"))

# 4. Compute correlation matrix
cor_mat <- cor(data_2)

# Visualise correlation matrix
corrplot(cor_mat, method = "color", type = "upper",
         tl.col = "black", tl.srt = 45,
         addCoef.col = "black", number.cex = 0.6,
         diag = FALSE,
         title = "Correlation matrix of selected variables")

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
which(abs(cor_mat) > 0.8 & abs(cor_mat) < 1, arr.ind = TRUE)

#excluding variables q40 and q45 because of high correlation
data_2 <- data_2[, !(names(data_2) %in% c("q40", "q45"))]

# 5. Scale the data (important for PCA)
data_scaled <- scale(data_2)

# 6. Run PCA
pca_res <- prcomp(data_scaled, center = TRUE, scale. = TRUE)

# 7. Scree / Elbow plot to decide how many PCs
fviz_eig(pca_res, addlabels = TRUE, ncp = 20) +
  ggtitle("Scree plot / Elbow plot of PCA") +
  theme_minimal()

# 8. Create reduced dataset of PCs for further modelling
# Choose k PCs based on cumulative variance or elbow rule
cumvar <- cumsum(pca_res$sdev^2 / sum(pca_res$sdev^2))
print(cumvar[1:25])  # see how many to take

k <- which(cumvar >= 0.70)[1]  # e.g. first PC count that reaches 70%
cat("Choosing k =", k, "components (>=70% variance)\n")
data_pcs <- as.data.frame(pca_res$x[,1:k])

# 9. Component (variable‐loading) analysis
# 9a. Variable contributions to PC1 & PC2
var=get_pca_var(pca_res)
fviz_contrib(pca_res, "var", axes=1, xtickslab.rt=90, fill = "#1E90FF")

var=get_pca_var(pca_res)
fviz_contrib(pca_res, "var", axes=2, xtickslab.rt=90, fill = "#1E90FF")

# 9b. Print loadings for first say 18 PCs
loadings <- pca_res$rotation[,1:18]
print(round(loadings,3))

# 10. Correlation‐quality measures plot (component correlations with variables or communalities)
# The tutorial shows e.g., the quality of representation of variables on the factor map
fviz_pca_var(pca_res, col.var="cos2",
             gradient.cols = c("lightblue","blue","navy"),
             repel = TRUE) +
  ggtitle("Quality of variable representation (cos2) on PCs") +
  theme_minimal()




#CLUSTERING
# 11. K-means clustering

#Checking if data is clusterable 
hopkins(data_pcs)
data_3 <- data_pcs[sample(nrow(data_pcs), 5000), ]
Optimal_Clusters_KMeans(data_3, max_clusters=10, plot_clusters=TRUE, criterion="silhouette")
#K=2
#K-MEANS
# Apply K-means with chosen k=2
km_res <- kmeans(data_3, centers = 2, nstart = 25)

#HIERARHICAL CLUSTERING
d <- dist(data_3, method = "euclidean")
hc <- agnes(d, method = "ward")
clust_hier <- cutree(hc, k = 2)
table(clust_hier)

hierarchical <-data_3 %>%
  mutate(cluster = clust_hier)

hc_hclust <- as.hclust(hc)
plot(hc_hclust, hang = 0.01, labels = FALSE, main = "Dendrogram - agnes")
rect.hclust(hc_hclust, k = 2, border = 2:5)

#DBSCAN
db <- fpc::dbscan(data_3, eps = 5, MinPts = 50)
dbscan <- data.frame(data_3, cluster = as.factor(db$cluster))
table(db$cluster)


diss.mat <- dist(data_3, method = "euclidean")
inertia <- matrix(0, nrow = 4, ncol = 3)
colnames(inertia) <- c("K-means.", "Hierarchical.", "DBSCAN")
rownames(inertia) <- c("intra-clust", "total", "percentage", "Q")

# K-means
inertia[1,1] <- withindiss(diss.mat, part = km_res$cluster)
inertia[2,1] <- inertdiss(diss.mat)
inertia[3,1] <- inertia[1,1] / inertia[2,1]
inertia[4,1] <- 1 - inertia[3,1]

#Hierarchical
inertia[1,2] <- withindiss(diss.mat, part = clust_hier)
inertia[2,2] <- inertdiss(diss.mat)
inertia[3,2] <- inertia[1,2] / inertia[2,2]
inertia[4,2] <- 1 - inertia[3,2]

# DBSCAN
inertia[1,3] <- withindiss(diss.mat, part = db$cluster)
inertia[2,3] <- inertdiss(diss.mat)
inertia[3,3] <- inertia[1,3] / inertia[2,3]
inertia[4,3] <- 1 - inertia[3,3]

round(inertia, 3)
#k-means is the best 

#######################
par(mfrow = c(1, 2))
data_3_clustered <- data.frame(data_3, cluster = as.factor(km_res$cluster))
# Boxplot dla PC1
boxplot(PC1 ~ cluster, data = data_3_clustered,
        main = "PC1 by Cluster",
        xlab = "Cluster", ylab = "PC1",
        col = c("#66c2a5", "#fc8d62"))

# Boxplot dla PC2
boxplot(PC2 ~ cluster, data = data_3_clustered,
        main = "PC2 by Cluster",
        xlab = "Cluster", ylab = "PC2",
        col = c("#8da0cb", "#e78ac3"))




# Visualize clusters on first two PCs
fviz_cluster(km_res, data = data_pcs,
             ellipse.type = "convex",
             geom = "point",
             ggtheme = theme_minimal()) +
  labs(title = "K-means clusters on PCA-reduced data")