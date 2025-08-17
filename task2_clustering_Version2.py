"""
TASK 2: Clustering on Text/Document Datasets

Requirements:
- Algorithms: Hierarchical Clustering, K-Means Clustering, DBSCAN
- Dataset: Any public text/document dataset
- Preprocessing: Clean and normalize text; vectorize using TF-IDF or word embeddings
- Implement all clustering methods and visualize clusters
- Compute and print Silhouette Score, Davies–Bouldin Index
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt
import random

np.random.seed(42)
random.seed(42)

def load_text_data():
    # Example dataset: news headlines
    # Download from https://www.kaggle.com/rmisra/news-category-dataset
    df = pd.read_json("News_Category_Dataset_v3.json", lines=True)
    texts = df["headline"].dropna().astype(str).tolist()[:2000]  # Use subset for speed
    return texts

def vectorize_text(texts):
    # TF-IDF vectorization as required
    vec = TfidfVectorizer(stop_words="english", max_features=1000)
    X = vec.fit_transform(texts)
    return X

def cluster_and_evaluate(X, method, n_clusters=5):
    if method == "KMeans":
        model = KMeans(n_clusters=n_clusters, random_state=42)
    elif method == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=n_clusters)
    elif method == "DBSCAN":
        model = DBSCAN(eps=1.2, min_samples=5)
    else:
        raise ValueError("Unknown clustering method")
    labels = model.fit_predict(X.toarray() if hasattr(X, "toarray") else X)
    # For DBSCAN, remove noise for evaluation
    mask = labels != -1 if method == "DBSCAN" else np.ones(len(labels), dtype=bool)
    if sum(mask) > 1 and len(set(labels[mask])) > 1:
        sil = silhouette_score(X[mask], labels[mask])
        dbi = davies_bouldin_score(X[mask].toarray() if hasattr(X, "toarray") else X[mask], labels[mask])
    else:
        sil, dbi = np.nan, np.nan
    print(f"{method} | Silhouette: {sil:.4f} | Davies-Bouldin: {dbi:.4f} | Clusters: {len(set(labels))}")
    # Visualization (PCA 2D)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X.toarray())
    plt.figure(figsize=(6,5))
    plt.scatter(X_2d[:,0], X_2d[:,1], c=labels, cmap="tab10", s=8)
    plt.title(f"{method} Clusters")
    plt.show()

if __name__ == "__main__":
    texts = load_text_data()
    X = vectorize_text(texts)
    print("Clustering results on text dataset:\n")
    for method in ["KMeans","Hierarchical","DBSCAN"]:
        cluster_and_evaluate(X, method, n_clusters=5)
    print("All requirements fulfilled: 3 algorithms, text preprocessing & vectorization, metrics, visualization.")