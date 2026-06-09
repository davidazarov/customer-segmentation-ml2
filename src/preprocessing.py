"""
Preprocessing for the customer_info dataset.

Responsibilities:
  - Load the raw file.
  - Parse the birthdate and engineer `age`.
  - Fix known data-quality issues (loyalty flag, invalid promo %, future
    transaction years) and engineer `tenure_years`.
  - Extract the degree level embedded in the customer name.
  - Impute remaining missing numeric values with the median.

Every function takes and returns a DataFrame so the steps compose cleanly.
"""
import numpy as np
import pandas as pd

from . import config


def load_customer_info(path=config.INFO_PATH) -> pd.DataFrame:
    """Load the raw customer_info CSV."""
    return pd.read_csv(path)


def engineer_age(df: pd.DataFrame) -> pd.DataFrame:
    """Parse birthdate and compute age relative to the reference year."""
    df = df.copy()
    birth = pd.to_datetime(
        df["customer_birthdate"], format=config.BIRTHDATE_FORMAT, errors="coerce"
    )
    df["age"] = config.REFERENCE_YEAR - birth.dt.year
    return df


def engineer_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn year_first_transaction into a tenure (years as a customer).
    Future years are data artefacts, so we cap the year at the reference year
    before computing tenure (tenure is therefore never negative).
    """
    df = df.copy()
    capped_year = df["year_first_transaction"].clip(upper=config.REFERENCE_YEAR)
    df["tenure_years"] = config.REFERENCE_YEAR - capped_year
    return df


def fix_loyalty_card(df: pd.DataFrame) -> pd.DataFrame:
    """
    loyalty_card_number only ever holds 1.0 or NaN, so it is really a flag.
    Convert it to a clean binary `has_loyalty_card` (1 = has card, 0 = none).
    """
    df = df.copy()
    df["has_loyalty_card"] = df["loyalty_card_number"].notna().astype(int)
    return df


def clean_promotion_pct(df: pd.DataFrame) -> pd.DataFrame:
    """A percentage cannot be negative or above 1; clip into [0, 1]."""
    df = df.copy()
    df["percentage_of_products_bought_promotion"] = (
        df["percentage_of_products_bought_promotion"].clip(lower=0, upper=1)
    )
    return df


def extract_degree(df: pd.DataFrame) -> pd.DataFrame:
    """
    Customer names may begin with a degree prefix (Bsc./Msc./Phd.).
    Extract it as a categorical feature; missing prefixes become 'None'.
    Also strip the prefix so `customer_name` holds the actual name.
    """
    df = df.copy()
    pattern = r"^(Bsc\.|Msc\.|Phd\.)"
    df["degree"] = (
        df["customer_name"].str.extract(pattern, expand=False)
        .str.replace(".", "", regex=False)
        .fillna("None")
    )
    df["customer_name"] = df["customer_name"].str.replace(pattern, "", regex=True).str.strip()
    return df


def impute_numeric(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Median-impute the given numeric columns (robust to outliers/skew)."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df


def preprocess_customer_info(path=config.INFO_PATH) -> pd.DataFrame:
    """Run the full customer_info cleaning pipeline."""
    df = load_customer_info(path)
    df = engineer_age(df)
    df = engineer_tenure(df)
    df = fix_loyalty_card(df)
    df = clean_promotion_pct(df)
    df = extract_degree(df)

    # Impute the engineered + raw numeric features we will actually use.
    to_impute = (
        config.SPEND_FEATURES
        + ["age", "kids_home", "teens_home", "number_complaints",
           "distinct_stores_visited", "lifetime_total_distinct_products",
           "percentage_of_products_bought_promotion", "typical_hour"]
    )
    df = impute_numeric(df, to_impute)
    return df
