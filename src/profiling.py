"""
Cluster profiling: summarise each segment so its behaviour can be interpreted
and targeted campaigns proposed.
"""
import pandas as pd

from . import config


def profile_clusters(df: pd.DataFrame, features=config.CLUSTERING_FEATURES) -> pd.DataFrame:
    """
    Mean of every clustering feature per cluster, plus the cluster size and
    its share of the customer base. Transposed so features are rows.
    """
    means = df.groupby("cluster")[features].mean().round(2)
    sizes = df["cluster"].value_counts().sort_index()
    means.insert(0, "n_customers", sizes)
    means.insert(1, "pct_of_base", (sizes / len(df) * 100).round(1))
    return means.T


def categorical_breakdown(df: pd.DataFrame, columns=("customer_gender", "degree")) -> dict:
    """Share of each category within every cluster (useful for profiling)."""
    out = {}
    for col in columns:
        if col in df.columns:
            out[col] = (
                pd.crosstab(df["cluster"], df[col], normalize="index")
                .mul(100).round(1)
            )
    return out


def save_cluster_assignments(df: pd.DataFrame, path):
    """
    Write the required deliverable: a CSV with exactly two columns,
    customer_id and cluster, covering every customer.
    """
    df[["customer_id", "cluster"]].to_csv(path, index=False)
    return path
