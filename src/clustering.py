"""
Clustering: scale the features, evaluate K via the elbow method and silhouette
score, then fit the final K-Means model.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config


def scale_features(df: pd.DataFrame, features=config.CLUSTERING_FEATURES):
    """Standardise the clustering features (mean 0, unit variance)."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[features])
    return scaled, scaler


def evaluate_k(scaled, k_range=config.K_RANGE, random_state=config.RANDOM_STATE):
    """
    For each candidate K, record inertia (for the elbow) and the silhouette
    score (higher = better separated clusters). Returns a tidy DataFrame.
    """
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(scaled)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(scaled, labels),
        })
    return pd.DataFrame(rows)


def plot_evaluation(metrics: pd.DataFrame, save_path=None):
    """Plot the elbow curve and silhouette scores side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(metrics["k"], metrics["inertia"], "o-", color="#2b6cb0")
    ax1.set_title("Elbow Method (Inertia)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.grid(alpha=0.3)

    ax2.plot(metrics["k"], metrics["silhouette"], "o-", color="#c05621")
    ax2.set_title("Silhouette Score")
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Silhouette score")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def fit_kmeans(scaled, k=config.DEFAULT_K, random_state=config.RANDOM_STATE):
    """Fit the final K-Means model and return (model, labels)."""
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(scaled)
    return km, labels


def plot_cluster_scatter(scaled, labels, save_path=None):
    """
    Project the scaled features onto their first two principal components and
    scatter the customers, coloured by cluster. Gives a visual sense of how
    separated the segments are.
    """
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(scaled)
    variance = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster_id in sorted(set(labels)):
        mask = labels == cluster_id
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   s=6, alpha=0.4, label=f"Cluster {cluster_id}")
    ax.set_title("Customer segments projected onto two principal components")
    ax.set_xlabel(f"PC1 ({variance[0]:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({variance[1]:.0f}% of variance)")
    ax.legend(markerscale=2.5, framealpha=0.9)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
