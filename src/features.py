"""
Basket feature engineering and merge with customer_info.

The basket file holds one row per transaction with `list_of_goods` stored as a
stringified Python list. We parse it, aggregate to one row per customer, then
left-join onto customer_info so that EVERY customer is retained (customers with
no baskets get 0-filled basket features).
"""
import ast

import pandas as pd

from . import config


def _safe_parse(goods: str) -> list:
    """Parse the stringified list of goods; return [] on any malformed value."""
    try:
        parsed = ast.literal_eval(goods)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def load_baskets(path=config.BASKET_PATH) -> pd.DataFrame:
    """Load the basket CSV and parse list_of_goods into real Python lists."""
    df = pd.read_csv(path)
    df["goods"] = df["list_of_goods"].apply(_safe_parse)
    df["n_items"] = df["goods"].apply(len)
    return df


def aggregate_basket_features(baskets: pd.DataFrame) -> pd.DataFrame:
    """
    One row per customer with behavioural basket features:
      - n_invoices: number of transactions
      - total_items_bought: total items across all invoices
      - avg_basket_size: mean items per invoice
      - distinct_products_basket: count of unique products ever bought
    """
    grouped = baskets.groupby("customer_id")
    distinct = grouped["goods"].apply(
        lambda series: len({item for basket in series for item in basket})
    )
    features = pd.DataFrame({
        "n_invoices": grouped.size(),
        "total_items_bought": grouped["n_items"].sum(),
        "avg_basket_size": grouped["n_items"].mean(),
        "distinct_products_basket": distinct,
    }).reset_index()
    return features


def merge_features(info: pd.DataFrame, basket_features: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join basket features onto the cleaned customer_info.
    Customers without baskets get 0 for every basket feature.
    """
    merged = info.merge(basket_features, on="customer_id", how="left")
    merged[config.BASKET_FEATURES] = merged[config.BASKET_FEATURES].fillna(0)
    return merged


def build_feature_table(info: pd.DataFrame, basket_path=config.BASKET_PATH) -> pd.DataFrame:
    """Full basket pipeline: load -> aggregate -> merge."""
    baskets = load_baskets(basket_path)
    basket_features = aggregate_basket_features(baskets)
    return merge_features(info, basket_features)
