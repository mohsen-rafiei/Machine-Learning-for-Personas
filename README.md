# Discovering User Groups with Machine Learning: A Practical Guide for UX Researchers

Understanding how different users interact with a product is one of the most valuable insights in UX research. Traditionally, personas are created through interviews, focus groups, or surveys, where researchers synthesize qualitative observations into representative user types. While this approach is powerful, it often relies on intuition and subjective interpretation. Machine learning can strengthen this process by revealing hidden patterns in quantitative data, helping you form personas that are grounded in evidence.

This guide explains how to use machine learning to categorize people into meaningful groups, and how to interpret those groups as UX personas.

## Why Use Machine Learning for Personas

Machine learning allows you to explore large and complex datasets to find patterns that would be hard to detect manually. Instead of guessing who your main user types are, you can discover them through the data.

For example, if you have a dataset with information about how users interact with your application, their demographics, preferences, or satisfaction ratings, machine learning can uncover groups of users who share similar characteristics or behaviors. These data-driven clusters then serve as the foundation for building accurate and actionable personas.

This method brings rigor and replicability to persona creation. It combines the strengths of quantitative discovery with the empathy and narrative depth of qualitative research.

### The Connection Between ML Clusters and UX Personas

When you have user data such as behaviors, preferences, demographics, survey responses, or usage patterns, machine learning can help you automatically discover hidden groups. These are clusters of people who are similar to each other but different from others.

The algorithm groups users so that those within a group have high similarity and those across groups have low similarity. The output might reveal patterns like fast efficiency-driven users, curious explorers who click around a lot, or hesitant and confused users.

ML-based clustering provides the quantitative foundation for personas. Traditional personas are often based on interviews, intuition, or qualitative synthesis, while ML-driven personas are based on statistical similarity patterns in user data. The number and nature of groups are discovered algorithmically, with each cluster described by its dominant variables or behaviors. This approach removes guesswork and supports data-driven validation of segments and their distinctiveness.

## Types of Data You Can Use

You can use any dataset that represents users and contains measurable variables describing them. The data can come from one or multiple sources:

- Surveys containing user attitudes, motivations, and satisfaction ratings
- Behavioral logs, such as task completion times, click counts, and session durations
- Demographic or contextual data such as age, gender, role, or expertise level
- Text responses or open-ended feedback (after being converted into numerical embeddings)
- Physiological or sensory measures in experimental UX contexts

The key is to represent each user as a set of numerical or categorical features that describe who they are or how they behave.

## Practice Dataset: MovieLens 1M (Large and Reliable)

For practicing the full workflow end to end on a large, trustworthy dataset, use the MovieLens 1M dataset from GroupLens. It contains 1,000,209 ratings from 6,040 users on 3,900 movies and has been widely used in research.

- Dataset homepage: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)
- Local copy in this repo: `data/ml-1m/`
- Original source download: `https://files.grouplens.org/datasets/movielens/ml-1m.zip`

Why it fits persona-style segmentation:
Users can be represented by behavioral features such as genre preferences, average ratings per genre, diversity of watched content, and engagement intensity. Clustering users on these features yields meaningful, behavior-based segments analogous to UX personas.

Example feature ideas:
- Mean rating by genre and count by genre
- Rating variance, activity span, recency
- Entropy of genres watched (preference diversity)

Quick-start loading examples

Python (feature sketch) using the local copy:

```python
import pandas as pd
base = "data/ml-1m"
ratings = pd.read_csv(f"{base}/ratings.dat", sep="::", engine="python",
                      names=["userId","movieId","rating","timestamp"]) 
movies = pd.read_csv(f"{base}/movies.dat", sep="::", engine="python",
                     names=["movieId","title","genres"]) 

# Build simple user-genre matrix (counts)
movies_exp = movies.assign(genres=movies.genres.str.split("|"))
movies_exp = movies_exp.explode("genres")
df = ratings.merge(movies_exp[["movieId","genres"]], on="movieId", how="left")
user_genre_counts = df.pivot_table(index="userId", columns="genres", values="rating", aggfunc="count").fillna(0)
```

R (feature sketch) using the local copy:

```r
library(readr)
library(dplyr)
library(tidyr)
library(utils)

base <- "data/ml-1m"

ratings <- read_delim(file.path(base, "ratings.dat"), delim = "::", escape_backslash = FALSE,
                      col_names = c("userId","movieId","rating","timestamp"),
                      progress = FALSE, trim_ws = TRUE)
movies  <- read_delim(file.path(base, "movies.dat"),  delim = "::", escape_backslash = FALSE,
                      col_names = c("movieId","title","genres"),
                      progress = FALSE, trim_ws = TRUE)

movies_long <- movies %>% separate_rows(genres, sep = "\\|")
df <- ratings %>% left_join(movies_long %>% select(movieId, genres), by = "movieId")
user_genre_counts <- df %>% count(userId, genres) %>% pivot_wider(names_from = genres, values_from = n, values_fill = 0)
```

Optional alternative: UCI Adult (48,842 rows). It is smaller but clean and well-known for tabular clustering and mixed-type preprocessing: [UCI Adult](https://archive.ics.uci.edu/ml/datasets/adult).

## Sample Size Requirements

The sample size you need for clustering or categorization depends on the method you choose, the number of features, and how distinct the natural groups are. Here is a practical guide:

**General Guidelines:**
- Minimum practical range: around 50 to 100 participants if the features are simple (e.g., a few survey scores)
- More reliable clustering: 200 to 500+ participants if you have many variables or expect overlapping groups
- Large-scale or behavioral data: thousands are ideal, but not always required

**Relationship Between Sample Size and Features:**
Aim for at least 5 to 10 observations per feature. For example, if you have 10 psychological scales, aim for at least 100 participants.

If your groups are very distinct, even a small dataset (like 40 to 60 people) can reveal clear clusters. But if groups are subtle or overlapping, you will need more data.

**Practical Recommendations:**

| Type of Dataset | Recommended Size | Notes |
|----------------|------------------|-------|
| Simple survey data (10-20 questions) | 100-200 | Fine for K-Means or hierarchical clustering |
| UX or psychology lab study | 40-80 | OK if clusters are large and clear |
| Large-scale behavioral or usage data | 500-10,000+ | Needed for subtle or high-dimensional differences |
| Text-based (topic/embedding clustering) | 300-1,000+ | Text variance is high, embeddings help |

## Machine Learning Methods for Categorizing People

When your goal is to categorize people in a dataset based on similarities, you are looking for unsupervised machine learning methods that discover natural groupings or latent structures without predefined labels. Here are the main approaches:

### 1. Clustering Methods

These directly divide people into groups (clusters) based on similarity metrics such as Euclidean or cosine distance.

**K-Means / K-Medoids:**
Classic algorithms that group individuals into k clusters by minimizing within-group variance. Works best for continuous numerical features (e.g., age, income, scores).

**Hierarchical Clustering (Agglomerative / Divisive):**
Builds a hierarchy (tree) of clusters. You can cut the tree at any level to decide how many groups you want. Good for visualizing how similar people are to one another.

**DBSCAN / HDBSCAN:**
Density-based methods that can find clusters of irregular shape and detect outliers. Great for messy, real-world datasets (e.g., user behavior logs).

**Gaussian Mixture Models (GMM):**
A probabilistic clustering method assuming each cluster is a Gaussian distribution. Useful when you want soft membership (e.g., a person can belong partly to more than one group).

### 2. Dimensionality Reduction + Clustering

If your dataset has many variables, you can first reduce complexity before clustering.

**PCA (Principal Component Analysis):**
Finds major axes of variation, then you can run K-Means on those components.

**t-SNE / UMAP:**
Non-linear methods for visualizing and discovering clusters in high-dimensional data. Often used for behavioral or psychological profiling (e.g., personality dimensions, game engagement data).

### 3. Topic Modeling & Embedding-Based Grouping

If your data includes text responses, comments, or reviews, you can categorize people by linguistic similarity.

**LDA (Latent Dirichlet Allocation):**
Clusters people based on shared word/topic distributions.

**BERT / Sentence Embeddings + Clustering:**
Convert each person's text into a vector (semantic embedding), then cluster those vectors.

### 4. Matrix Factorization / Latent Space Methods

When your dataset is a user-item matrix (like ratings or usage frequencies):

**Non-negative Matrix Factorization (NMF):**
Finds latent user groups based on shared activity patterns.

**Collaborative Filtering Models (e.g., SVD):**
Identify groups of similar users through factorization.

### 5. Graph-Based Clustering

If relationships between people matter (e.g., social connections, co-play, co-purchase):

**Community Detection (e.g., Louvain, Girvan–Newman):**
Finds groups of tightly connected individuals in a network.

**Graph Neural Networks (GNNs):**
Learn embeddings of nodes (people) that reflect their relational similarity.

### 6. Mixed Data Approaches

If your data includes both categorical and numerical features:

**K-Prototypes / Gower Distance + Hierarchical Clustering:**
Designed for mixed-type data (e.g., age, gender, occupation, satisfaction scores).

## The Logic Behind Group Discovery

The goal of unsupervised machine learning in this context is to group people based on similarity. The algorithm measures how close or distant users are from each other in a multidimensional space formed by their attributes.

Users who are close together form a cluster. Each cluster ideally represents a distinct type of user. You can then examine what defines each group and interpret those features to tell the story of that persona.

## Step-by-Step Process

### Step 1: Collect and Prepare the Data

Start by gathering user data from relevant sources. Once you have it, clean it carefully. This involves removing incomplete cases, normalizing numerical values, and encoding categorical variables so that algorithms can interpret them.

If your dataset contains many variables, you can use dimensionality reduction techniques such as Principal Component Analysis (PCA) to simplify it while keeping most of the variation.

**Example in Python:**

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

# Reduce dimensions for visualization or clustering
pca = PCA(n_components=5)
X_pca = pca.fit_transform(X_scaled)
```

**Example in R:**

```r
library(cluster)
library(factoextra)

# Standardize data
data_scaled <- scale(data)

# Perform PCA
pca_result <- prcomp(data_scaled, scale. = TRUE)
data_pca <- pca_result$x[, 1:5]
```

### Step 2: Choose the Right Clustering Method

Several algorithms can be used to find natural groupings. The best one depends on your data's structure and size.

**K-Means Clustering**

Simple and efficient for numerical data. You must specify how many groups you expect.

**Python:**

```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_pca)
data["Cluster"] = clusters
```

**R:**

```r
library(cluster)
kmeans_result <- kmeans(data_pca, centers = 3, nstart = 25)
data$Cluster <- kmeans_result$cluster
```

**Hierarchical Clustering**

Builds a hierarchy of clusters that you can visualize as a tree (dendrogram). It does not require predefining the number of groups and is easy to interpret.

**R:**

```r
# Calculate distance matrix
dist_matrix <- dist(data_scaled)

# Perform hierarchical clustering
hc_result <- hclust(dist_matrix, method = "ward.D2")
plot(hc_result)

# Cut tree to get clusters
data$Cluster <- cutree(hc_result, k = 3)
```

**DBSCAN or HDBSCAN**

These algorithms can identify clusters of arbitrary shape and automatically detect outliers. They are useful when the number of groups is unknown or when you expect noise in the data.

**Gaussian Mixture Models**

A probabilistic approach where each cluster is treated as a Gaussian distribution. Useful when users can belong partly to multiple groups.

### Step 3: Evaluate the Number of Clusters

Finding the right number of groups is critical. Too few and distinct user types are merged. Too many and you end up with noise.

Common techniques include:

**Elbow Method:**
Plot the within-cluster variance as a function of the number of clusters and look for the point where adding more clusters no longer improves the fit significantly.

**Silhouette Score:**
Measures how well each user fits within its assigned cluster compared to others. Higher scores indicate clearer separation.

**Python:**

```python
from sklearn.metrics import silhouette_score

for k in range(2, 10):
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(X_pca)
    score = silhouette_score(X_pca, labels)
    print(f"k={k}, silhouette={score}")
```

**R:**

```r
library(factoextra)
library(cluster)

# Elbow method
fviz_nbclust(data_scaled, kmeans, method = "wss")

# Silhouette method
fviz_nbclust(data_scaled, kmeans, method = "silhouette")

# Calculate silhouette scores
silhouette_scores <- numeric(9)
for(k in 2:10) {
    km_result <- kmeans(data_scaled, centers = k, nstart = 25)
    sil <- silhouette(km_result$cluster, dist(data_scaled))
    silhouette_scores[k-1] <- mean(sil[,3])
    cat("k=", k, ", silhouette=", mean(sil[,3]), "\n")
}
```

### Step 4: Interpret and Label the Clusters

Once the algorithm assigns each user to a cluster, you need to make sense of what defines each one. This is where the human insight in UX research comes in.

**Profile Each Group**

Compute descriptive statistics or averages for each cluster. Identify the features that make them distinct.

**Python:**

```python
cluster_summary = data.groupby("Cluster").mean()
print(cluster_summary)
```

**R:**

```r
library(dplyr)
cluster_summary <- data %>%
  group_by(Cluster) %>%
  summarise_all(mean)
print(cluster_summary)
```

**Label the Clusters Meaningfully**

Translate the quantitative differences into qualitative narratives. For example:

- Cluster 0: Confident and efficient users who finish tasks quickly and report high satisfaction
- Cluster 1: Explorers who spend more time navigating but enjoy the process
- Cluster 2: Struggling novices who make frequent errors and show frustration

**Validate the Interpretation**

Revisit interview data or observational notes to see if these group patterns align with real behaviors or experiences.

### Step 5: Visualize the Results

Visualizations help you communicate patterns clearly.

Use techniques like t-SNE or UMAP to project high-dimensional clusters into two dimensions. You can then visualize how groups separate visually.

**Python:**

```python
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, random_state=42)
X_embedded = tsne.fit_transform(X_pca)

plt.scatter(X_embedded[:,0], X_embedded[:,1], c=data["Cluster"], cmap="viridis")
plt.title("User Clusters (t-SNE visualization)")
plt.show()
```

**R:**

```r
library(Rtsne)
library(ggplot2)

# Perform t-SNE
tsne_result <- Rtsne(data_pca, dims = 2, perplexity = 30, verbose = TRUE)

# Create visualization
tsne_df <- data.frame(
  x = tsne_result$Y[,1],
  y = tsne_result$Y[,2],
  Cluster = factor(data$Cluster)
)

ggplot(tsne_df, aes(x = x, y = y, color = Cluster)) +
  geom_point() +
  labs(title = "User Clusters (t-SNE visualization)") +
  theme_minimal()
```

A well-separated cluster plot provides confidence that your discovered personas are meaningfully distinct.

### Step 6: Translate Clusters into UX Personas

Now that you have clear clusters, the next step is to humanize them.

**Combine Quantitative and Qualitative Insights**

Enrich each cluster with real user quotes, observed behaviors, and context. Numbers describe what they do; stories explain why.

**Create Persona Profiles**

Summarize each cluster with a name, goals, frustrations, motivations, and representative metrics.

**Example Personas:**

- **The Optimizer:** Works quickly, values efficiency, skips tutorials.
- **The Explorer:** Likes discovering features, spends time experimenting.
- **The Learner:** Struggles initially but improves with support.

**Validate Personas with Stakeholders**

Share these personas with your team or through workshops. Ask whether these user types feel realistic and actionable.

**Iterate and Update Over Time**

As new user data arrives, rerun clustering to see if personas evolve. ML-driven personas can be dynamic and continuously refined.

## Common Pitfalls and Best Practices

1. **Do not skip data cleaning.** Poor preprocessing creates misleading clusters.

2. **Avoid overinterpreting random patterns.** Validate clusters with real behavior or qualitative evidence.

3. **Check for imbalance.** If one cluster is too large or too small, reconsider the number of groups.

4. **Use domain knowledge.** Machine learning finds patterns, but it does not know what matters to users. Your expertise provides meaning.

5. **Document every step.** Transparency is essential for reproducibility and credibility, especially when sharing results with stakeholders.

## Example Workflow Summary

1. Collect user data (survey, behavioral, or mixed)
2. Clean and standardize variables
3. Optionally reduce dimensions (PCA or UMAP)
4. Cluster users using K-Means or another suitable algorithm
5. Evaluate the number and stability of clusters
6. Interpret results and label clusters meaningfully
7. Visualize the outcome
8. Enrich each cluster with qualitative context
9. Create narrative UX personas from the clusters
10. Reassess and refine as more data becomes available

## Evaluating Whether You Have Enough Data

You can check clustering stability instead of guessing:

**Bootstrap Resampling:**
Run clustering many times with subsets and see if the same people keep grouping together.

**Silhouette Score / Dunn Index:**
If they are consistently high, your sample is adequate for the structure you are finding.

**Visualization (t-SNE or UMAP):**
If clusters look well separated in low dimensions, it is often a good sign.

## Conclusion

Machine learning does not replace human-centered design. It enhances it by revealing structure where intuition alone might miss it. By combining quantitative discovery with qualitative understanding, UX researchers can create personas that are both data-grounded and empathetic.

Using clustering for persona creation leads to a clearer understanding of user diversity, helps prioritize design decisions, and supports personalization strategies. Most importantly, it transforms personas from static artifacts into living models that can evolve with real user data.

## Resources

This guide provides a practical introduction to using machine learning for persona development in UX research. For more detailed information on specific algorithms, statistical validation methods, or advanced techniques, consult specialized resources on clustering methods and persona development practices.

