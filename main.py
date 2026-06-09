"""
End-to-end customer segmentation pipeline.

Run from the project root:
    python main.py

Produces (in ./outputs):
    - cluster_evaluation.png      elbow + silhouette plots
    - cluster_assignments.csv     deliverable: customer_id, cluster (all customers)
    - cluster_profiles.csv        mean feature values per segment
    - cluster_promotions.csv      per-cluster association rules (FP-Growth)
"""
from src import config, preprocessing, features, clustering, profiling, promotions


def main():
    config.OUTPUT_DIR.mkdir(exist_ok=True)

    # --- 1. Preprocess customer_info ----------------------------------------
    print("1. Preprocessing customer_info ...")
    info = preprocessing.preprocess_customer_info()
    print(f"   {len(info):,} customers loaded and cleaned.")

    # --- 2. Engineer basket features and merge ------------------------------
    print("2. Building basket features and merging ...")
    data = features.build_feature_table(info)
    print(f"   Feature table: {data.shape[0]:,} rows x {data.shape[1]} columns.")

    # --- 3. Scale + evaluate number of clusters -----------------------------
    print("3. Scaling features and evaluating k ...")
    scaled, _ = clustering.scale_features(data)
    metrics = clustering.evaluate_k(scaled)
    print(metrics.to_string(index=False))
    clustering.plot_evaluation(metrics, save_path=config.OUTPUT_DIR / "cluster_evaluation.png")

    # --- 4. Fit final K-Means -----------------------------------------------
    print(f"4. Fitting K-Means with k={config.DEFAULT_K} ...")
    _, labels = clustering.fit_kmeans(scaled, k=config.DEFAULT_K)
    data["cluster"] = labels
    clustering.plot_cluster_scatter(
        scaled, labels, save_path=config.OUTPUT_DIR / "cluster_scatter.png"
    )

    # --- 5. Deliverables: assignments + profiles ----------------------------
    print("5. Saving deliverables ...")
    profiling.save_cluster_assignments(data, config.OUTPUT_DIR / "cluster_assignments.csv")
    profiles = profiling.profile_clusters(data)
    profiles.to_csv(config.OUTPUT_DIR / "cluster_profiles.csv")
    print(profiles.to_string())

    # --- 6. Market basket analysis: per-cluster association rules -----------
    print("6. Mining association rules per cluster (FP-Growth) ...")
    assignments = data[["customer_id", "cluster"]]
    rules = promotions.mine_cluster_promotions(config.BASKET_PATH, assignments)
    promotions.save_promotions(rules, config.OUTPUT_DIR / "cluster_promotions.csv")
    print(f"   {len(rules):,} rules across {rules['cluster'].nunique()} clusters.")

    print("\nDone. Outputs written to ./outputs")


if __name__ == "__main__":
    main()
