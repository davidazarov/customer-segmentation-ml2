"""
Market basket analysis per cluster.

Mines association rules with FP-Growth on each segment's baskets and exports
the rules used to build targeted "buy X, get a discount on Y" campaigns.
Output columns: antecedents, consequents, confidence, lift, cluster.

Requires mlxtend:  pip install mlxtend
"""
import ast

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from . import config

# Rule-mining thresholds (kept here so they are easy to tune / reproduce).
MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.10
MIN_LIFT = 1.0


def _parse_goods(value) -> list:
    """Parse the stringified basket into a real list (empty on failure)."""
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def load_baskets_with_clusters(basket_path, assignments: pd.DataFrame) -> pd.DataFrame:
    """Load baskets, parse goods, and attach each basket's cluster label."""
    baskets = pd.read_csv(basket_path)
    baskets["goods"] = baskets["list_of_goods"].apply(_parse_goods)
    return baskets.merge(assignments[["customer_id", "cluster"]],
                         on="customer_id", how="inner")


def rules_for_transactions(transactions) -> pd.DataFrame:
    """Run FP-Growth + association rules on a list of baskets."""
    encoder = TransactionEncoder()
    onehot = pd.DataFrame(
        encoder.fit_transform(transactions), columns=encoder.columns_
    )
    frequent = fpgrowth(onehot, min_support=MIN_SUPPORT, use_colnames=True)
    if frequent.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "confidence", "lift"])
    rules = association_rules(frequent, metric="lift", min_threshold=MIN_LIFT)
    return rules[rules["confidence"] >= MIN_CONFIDENCE]


def _format_itemset(itemset) -> str:
    """Turn a frozenset of items into a clean, sorted, comma-joined string."""
    return ", ".join(sorted(itemset))


def mine_cluster_promotions(basket_path, assignments: pd.DataFrame) -> pd.DataFrame:
    """
    Mine association rules separately for every cluster and return one tidy
    table with the cluster label attached.
    """
    baskets = load_baskets_with_clusters(basket_path, assignments)
    all_rules = []
    for cluster_id, group in baskets.groupby("cluster"):
        rules = rules_for_transactions(group["goods"])
        if rules.empty:
            continue
        rules = rules[["antecedents", "consequents", "confidence", "lift"]].copy()
        rules["antecedents"] = rules["antecedents"].apply(_format_itemset)
        rules["consequents"] = rules["consequents"].apply(_format_itemset)
        rules["cluster"] = cluster_id
        all_rules.append(rules)

    if not all_rules:
        return pd.DataFrame(columns=["antecedents", "consequents", "confidence", "lift", "cluster"])

    combined = pd.concat(all_rules, ignore_index=True)
    return combined.sort_values(["cluster", "lift"], ascending=[True, False])


def save_promotions(rules: pd.DataFrame, path):
    """Write the promotions/association-rules table to CSV."""
    rules.to_csv(path, index=False)
    return path
