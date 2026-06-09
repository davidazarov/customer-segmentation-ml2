"""
Central configuration: file paths, reference dates, and the feature lists
used for clustering. Keeping these in one place keeps the rest of the code DRY
and makes the pipeline easy to reproduce / re-run.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------------
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
INFO_PATH = DATA_DIR / "customer_info.csv"
BASKET_PATH = DATA_DIR / "customer_basket.csv"

# --- Reference point for age / tenure ----------------------------------------
# The dataset contains future transaction years (data artefacts), so we anchor
# age and tenure to a fixed reference year. Adjust if you know the true
# collection date; everything downstream stays reproducible.
REFERENCE_YEAR = 2025
BIRTHDATE_FORMAT = "%m/%d/%Y %I:%M %p"  # e.g. "02/12/1970 01:36 PM"

# --- Clustering --------------------------------------------------------------
RANDOM_STATE = 42
K_RANGE = range(2, 11)  # candidate cluster counts for elbow / silhouette
DEFAULT_K = 4           # chosen after inspecting the elbow & silhouette plots

# --- Feature groups ----------------------------------------------------------
# Lifetime spend across product categories.
SPEND_FEATURES = [
    "lifetime_spend_groceries",
    "lifetime_spend_electronics",
    "lifetime_spend_vegetables",
    "lifetime_spend_nonalcohol_drinks",
    "lifetime_spend_alcohol_drinks",
    "lifetime_spend_meat",
    "lifetime_spend_fish",
    "lifetime_spend_hygiene",
    "lifetime_spend_videogames",
    "lifetime_spend_petfood",
]

# Demographic / behavioural features engineered or kept as-is.
DEMOGRAPHIC_FEATURES = [
    "age",
    "kids_home",
    "teens_home",
    "tenure_years",
]

BEHAVIOUR_FEATURES = [
    "number_complaints",
    "distinct_stores_visited",
    "lifetime_total_distinct_products",
    "percentage_of_products_bought_promotion",
    "typical_hour",
    "has_loyalty_card",
]

# Features engineered from the basket dataset (per customer).
BASKET_FEATURES = [
    "n_invoices",
    "total_items_bought",
    "avg_basket_size",
    "distinct_products_basket",
]

# The full set fed into the scaler + K-Means.
# (IDs, name, gender, raw birthdate, lat/long and the raw loyalty card number
#  are deliberately excluded from the distance computation.)
CLUSTERING_FEATURES = (
    SPEND_FEATURES + DEMOGRAPHIC_FEATURES + BEHAVIOUR_FEATURES + BASKET_FEATURES
)
