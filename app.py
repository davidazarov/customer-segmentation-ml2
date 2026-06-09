"""
Customer Segmentation - Final Interactive Presentation
Machine Learning II | NOVA IMS

Run with:
    streamlit run app.py

Expects these pipeline artefacts in ./outputs:
    cluster_evaluation.png, cluster_profiles.csv,
    cluster_assignments.csv, cluster_promotions.csv
"""
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Page configuration & styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Customer Segmentation | NOVA IMS",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# The app pins a light theme via .streamlit/config.toml. The CSS below also
# sets explicit colours so cards stay readable even if the theme is overridden.
st.markdown(
    """
    <style>
        .main .block-container {padding-top: 2rem; max-width: 1300px;}
        h1, h2, h3, h4 {color: #1a365d;}
        div[data-testid="stMetric"] {
            background: #f7fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 16px 18px;
        }
        div[data-testid="stMetric"] label p {color: #4a5568 !important;}
        div[data-testid="stMetricValue"] {color: #2b6cb0;}
        .section-card {
            background: #f7fafc;
            color: #2d3748;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #2b6cb0;
            border-radius: 10px;
            padding: 18px 22px;
            margin-bottom: 12px;
            font-size: 1.02rem;
            line-height: 1.6;
        }
        .section-card b {color: #1a365d;}
        .segment-card {
            background: #ffffff;
            color: #2d3748;
            border: 1px solid #e2e8f0;
            border-top: 4px solid #2b6cb0;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 10px;
        }
        .segment-card h4 {margin-top: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

OUTPUTS = Path("outputs")

# Human-readable segment labels and narrative profiles for the k=4 solution.
# Unknown cluster ids fall back to generic handling.
CLUSTER_NAMES = {
    0: "Tech & Gaming Enthusiasts",
    1: "Frequent Everyday Shoppers",
    2: "Promotion-Driven Value Shoppers",
    3: "High-Value Family Households",
}

CLUSTER_DESCRIPTIONS = {
    0: (
        "The smallest but highest-tech segment. They spend far more on electronics "
        "and video games than any other group, shop later in the day, visit few "
        "stores, and have the lowest loyalty-card uptake and smallest households. "
        "Their baskets are dominated by gadgets such as headphones and earbuds."
    ),
    1: (
        "The most engaged shoppers by frequency: they make the most transactions and "
        "buy the most items overall, with high spend on vegetables and everyday "
        "household and hygiene products. Routine, high-frequency shoppers who fill "
        "regular baskets and respond well to relevance and convenience."
    ),
    2: (
        "The largest segment and the most price-sensitive: the highest share of "
        "purchases made on promotion, the fewest transactions, and mid-to-low spend. "
        "Deal-driven shoppers whose baskets centre on fresh produce; lifting their "
        "visit frequency is the main growth opportunity."
    ),
    3: (
        "The highest-value households: by far the largest grocery spend, the most "
        "children and teenagers at home, the longest tenure, the widest product "
        "range, and the highest loyalty-card adoption. Their baskets are built around "
        "family breakfast and staple goods."
    ),
}

# Creative, product-agnostic campaign templates. The product names are filled in
# at runtime from each cluster's strongest association rule, so the wording stays
# creative while never contradicting the segment's interpretation.
CLUSTER_CAMPAIGN_TEMPLATE = {
    0: "🎧 Bundle deal: buy {a}, get {b} at 30% off.",
    1: "🛒 Buy {a}, get {b} half-price.",
    2: "🥗 Stock-up special: buy {a} and get {b} on us.",
    3: "🍳 Family combo: buy {a}, get a discount on {b}.",
}
DEFAULT_CAMPAIGN_TEMPLATE = "Buy {a}, get a discount on {b}."


def cluster_label(cluster_id) -> str:
    try:
        return CLUSTER_NAMES.get(int(cluster_id), f"Cluster {cluster_id}")
    except (TypeError, ValueError):
        return f"Cluster {cluster_id}"


# --------------------------------------------------------------------------- #
# Cached, defensive data loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_csv(path: Path, **kwargs):
    """Load a CSV defensively; return None if missing or unreadable."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except Exception:  # noqa: BLE001 - never crash the presentation
        return None


def file_status_sidebar():
    st.sidebar.header("📁 Pipeline Artefacts")
    expected = {
        "Cluster evaluation plot": OUTPUTS / "cluster_evaluation.png",
        "Cluster profiles": OUTPUTS / "cluster_profiles.csv",
        "Cluster assignments": OUTPUTS / "cluster_assignments.csv",
        "Cluster promotions": OUTPUTS / "cluster_promotions.csv",
    }
    for label, path in expected.items():
        if path.exists():
            st.sidebar.success(label, icon="✅")
        else:
            st.sidebar.error(f"{label} — missing", icon="⚠️")


def get_clusters(profiles, promotions):
    """Determine cluster ids from whatever data is available."""
    if profiles is not None:
        raw = list(profiles.columns)
    elif promotions is not None and "cluster" in promotions.columns:
        raw = sorted(promotions["cluster"].unique())
    else:
        raw = []
    norm = []
    for c in raw:
        try:
            norm.append(int(c))
        except (TypeError, ValueError):
            norm.append(c)
    return norm


def profile_row(profiles, name):
    """Return a profile row as a numeric Series keyed by cluster, or None."""
    if profiles is None or name not in profiles.index:
        return None
    return pd.to_numeric(profiles.loc[name], errors="coerce")


# --------------------------------------------------------------------------- #
# Load everything once
# --------------------------------------------------------------------------- #
profiles = load_csv(OUTPUTS / "cluster_profiles.csv", index_col=0)
assignments = load_csv(OUTPUTS / "cluster_assignments.csv")
promotions = load_csv(OUTPUTS / "cluster_promotions.csv")
eval_img = OUTPUTS / "cluster_evaluation.png"

file_status_sidebar()
st.sidebar.markdown("---")
st.sidebar.caption(
    "Machine Learning II — Data Science Degree\nNOVA IMS\n\n"
    "Unsupervised segmentation (K-Means) + FP-Growth market basket analysis."
)

clusters = get_clusters(profiles, promotions)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🛒 Customer Segmentation & Targeted Marketing")
st.markdown(
    "#### Turning behavioural data into measurable marketing ROI &nbsp;|&nbsp; "
    "*Machine Learning II — NOVA IMS*"
)
st.markdown("---")

# =========================================================================== #
# 1. EXECUTIVE SUMMARY
# =========================================================================== #
st.header("1 · Executive Summary")
st.markdown(
    """
    <div class="section-card">
    Generic, one-size-fits-all marketing wastes budget on customers who will never
    respond. This project applies <b>unsupervised machine learning</b> to a retail
    customer base to discover the natural groups that already exist within it, then
    designs a distinct campaign for each one.<br><br>
    We combine <b>K-Means clustering</b> on demographic and lifetime-spend behaviour
    with <b>FP-Growth market basket analysis</b> to mine real product-association
    rules. The result is a set of <i>data-driven</i> “buy X, get a discount on Y”
    promotions tailored to each segment — designed to lift basket size, conversion,
    and retention while protecting margin.
    </div>
    """,
    unsafe_allow_html=True,
)

total_customers = None
largest_share = None
if assignments is not None and "cluster" in assignments.columns:
    total_customers = len(assignments)
    largest_share = assignments["cluster"].value_counts(normalize=True).max() * 100
elif profiles is not None and "n_customers" in profiles.index:
    total_customers = int(profile_row(profiles, "n_customers").sum())

n_segments = len(clusters) if clusters else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers Analysed", f"{total_customers:,}" if total_customers else "—")
c2.metric("Segments Identified", n_segments if n_segments else "—")
c3.metric("Largest Segment", f"{largest_share:.0f}%" if largest_share else "—")
c4.metric("Rule-Mining Method", "FP-Growth")

# =========================================================================== #
# 2. EDA & PRE-PROCESSING
# =========================================================================== #
st.header("2 · Exploratory Data Analysis & Pre-Processing")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Data preparation")
    st.markdown(
        """
        - **Missing values** in the demographic and spend fields were filled with the
          **median**, which is robust to the heavy skew in the lifetime-spend columns.
        - The loyalty-card field (only ever present or blank) was recoded into a clean
          **has-loyalty-card** flag rather than treated as a number.
        - Invalid **negative promotion percentages** and **future transaction years**
          were corrected before any feature engineering.
        - A customer **age** was derived from the birth date and a **tenure** measure
          from the year of first transaction.
        """
    )
with col_b:
    st.subheader("Basket processing & scaling")
    st.markdown(
        """
        - Each transaction's list of products was **parsed from text into a real list**
          so it could be analysed.
        - Per-customer basket features were engineered — **invoice count, total items,
          average basket size, and distinct products** — and joined so that every
          customer is retained, even those without baskets.
        - All numerical features were **standardised** so that high-magnitude spend
          columns do not dominate the distance measure used by the clustering.
        """
    )

st.info(
    "All processing is handled by versioned pipeline modules; this application only "
    "presents the final results.",
    icon="🧹",
)

# Segment-size overview (purely from the artefacts).
sizes = None
if assignments is not None and "cluster" in assignments.columns:
    counts = assignments["cluster"].value_counts().sort_index()
    sizes = pd.DataFrame({
        "Segment": [cluster_label(c) for c in counts.index],
        "Customers": counts.values,
    }).set_index("Segment")
elif profiles is not None and "n_customers" in profiles.index:
    row = profile_row(profiles, "n_customers")
    sizes = pd.DataFrame({
        "Segment": [cluster_label(c) for c in row.index],
        "Customers": row.values,
    }).set_index("Segment")

if sizes is not None:
    st.subheader("Customer distribution across segments")
    st.bar_chart(sizes, height=260, color="#2b6cb0")

# =========================================================================== #
# 3. CUSTOMER SEGMENTATION & CLUSTERING
# =========================================================================== #
st.header("3 · Customer Segmentation & Clustering")

seg_left, seg_right = st.columns([3, 2])
with seg_left:
    st.subheader("Choosing the number of clusters")
    if eval_img.exists():
        st.image(str(eval_img), use_container_width=True,
                 caption="Elbow method (inertia) and silhouette score across candidate k.")
    else:
        st.warning("Cluster evaluation plot not found in the outputs folder.", icon="⚠️")
with seg_right:
    st.subheader("Why this number of segments?")
    st.markdown(
        """
        The **elbow** of the inertia curve and the **silhouette score** were read
        together. Beyond the chosen number of clusters, the gain in compactness
        flattens while the extra clusters stop being meaningfully distinct.

        We selected the solution that best balanced **statistical separation** with
        **business interpretability** — segments that are not only mathematically
        valid but also genuinely actionable for marketing.
        """
    )
    if n_segments:
        st.success(f"Final solution: **{n_segments} customer segments**.", icon="🎯")

# 2D projection of the segments.
scatter_img = OUTPUTS / "cluster_scatter.png"
if scatter_img.exists():
    st.subheader("How separated are the segments?")
    sc_left, sc_right = st.columns([3, 2])
    with sc_left:
        st.image(str(scatter_img), use_container_width=True,
                 caption="Customers projected onto their first two principal components, "
                         "coloured by segment.")
    with sc_right:
        st.markdown(
            """
            Reducing the standardised features to two principal components lets us
            *see* the segmentation. Each colour is a segment; the clearly different
            regions confirm the groups are behaviourally distinct rather than
            arbitrary slices of one blob.

            The components capture only part of the total variance, so some overlap at
            the boundaries is expected — real customers shade gradually from one
            profile into the next.
            """
        )

# Spend profile chart across categories.
if profiles is not None:
    spend_rows = [r for r in profiles.index if str(r).startswith("lifetime_spend_")]
    if spend_rows:
        spend_df = profiles.loc[spend_rows].apply(pd.to_numeric, errors="coerce")
        spend_df.index = [r.replace("lifetime_spend_", "").replace("_", " ").title()
                          for r in spend_df.index]
        spend_df.columns = [cluster_label(c) for c in spend_df.columns]
        st.subheader("Average lifetime spend by category and segment")
        st.bar_chart(spend_df, height=380)
        st.caption("Each colour is a segment; taller bars mean higher average spend in "
                   "that category. This is what makes the segments behaviourally distinct.")

# Per-segment narrative cards.
st.subheader("Segment profiles at a glance")
if clusters:
    cols = st.columns(2)
    pct = profile_row(profiles, "pct_of_base")
    for i, cl in enumerate(clusters):
        with cols[i % 2]:
            share = ""
            if pct is not None and str(cl) in pct.index:
                share = f" · {pct[str(cl)]:.0f}% of base"
            desc = CLUSTER_DESCRIPTIONS.get(
                cl, "A distinct behavioural segment identified by the model.")
            st.markdown(
                f"""
                <div class="segment-card">
                <h4>{cluster_label(cl)}{share}</h4>
                {desc}
                </div>
                """,
                unsafe_allow_html=True,
            )

# Full numeric profile table.
st.subheader("Full segment profile table")
if profiles is not None:
    display_profiles = profiles.copy()
    display_profiles.columns = [cluster_label(c) for c in display_profiles.columns]
    st.dataframe(
        display_profiles.style.background_gradient(axis=1, cmap="Blues"),
        use_container_width=True,
    )
    st.caption("Rows are features; columns are segments. Darker shading = higher value "
               "across segments for that feature.")
else:
    st.warning("Cluster profiles file not found — cannot display the profile table.",
               icon="⚠️")

# =========================================================================== #
# 4. TARGETED PROMOTION
# =========================================================================== #
st.header("4 · Targeted Promotion")
st.markdown(
    "Each tab presents the **data-driven campaigns** for one segment, built from the "
    "**highest-lift, highest-confidence** association rules mined for that group. "
    "Lift above 1 means the two products are bought together more often than chance."
)


def top_table(rules: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("antecedents", "consequents", "confidence", "lift")
            if c in rules.columns]
    out = rules[cols].copy()
    if "confidence" in out.columns:
        out["confidence"] = (out["confidence"] * 100).round(1).astype(str) + "%"
    if "lift" in out.columns:
        out = out.sort_values("lift", ascending=False)
        out["lift"] = out["lift"].round(2)
    return out


def render_promotions_for_cluster(cl, rules: pd.DataFrame):
    if rules.empty:
        st.info("No association rules met the thresholds for this segment.", icon="ℹ️")
        return

    sort_cols = [c for c in ("lift", "confidence") if c in rules.columns]
    top = rules.sort_values(sort_cols, ascending=False).head(5) if sort_cols else rules.head(5)

    # Headline campaign is built from this segment's single strongest rule, so it
    # always matches the data displayed below it.
    best = top.iloc[0]
    template = CLUSTER_CAMPAIGN_TEMPLATE.get(cl, DEFAULT_CAMPAIGN_TEMPLATE)
    headline = template.format(
        a=best.get("antecedents", "selected items"),
        b=best.get("consequents", "a related product"),
    )
    st.markdown(
        f"""<div class="section-card"><b>Suggested headline campaign:</b> {headline}</div>""",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    if "lift" in rules.columns:
        m1.metric("Best Lift", f"{rules['lift'].max():.2f}×")
    if "confidence" in rules.columns:
        m2.metric("Best Confidence", f"{rules['confidence'].max() * 100:.0f}%")
    m3.metric("Rules Available", f"{len(rules):,}")

    st.markdown("##### 🎁 Data-driven campaign ideas")
    for _, row in top.iterrows():
        antecedent = str(row.get("antecedents", "selected items"))
        consequent = str(row.get("consequents", "a related product"))
        lift = row.get("lift", float("nan"))
        conf = row.get("confidence", float("nan"))
        lift_txt = f"{lift:.2f}×" if pd.notna(lift) else "n/a"
        conf_txt = f"{conf * 100:.0f}%" if pd.notna(conf) else "n/a"
        st.success(
            f"**Buy {antecedent} → get a discount on {consequent}**  \n"
            f"Lift **{lift_txt}** · Confidence **{conf_txt}** — buyers of "
            f"{antecedent} are {lift_txt} more likely to also buy {consequent}.",
            icon="🛍️",
        )

    with st.expander("See all top rules for this segment"):
        st.dataframe(top_table(top), use_container_width=True, hide_index=True)


if promotions is not None and "cluster" in promotions.columns and clusters:
    tabs = st.tabs([cluster_label(c) for c in clusters])
    for tab, cl in zip(tabs, clusters):
        with tab:
            st.markdown(f"### {cluster_label(cl)}")
            cluster_rules = promotions[
                promotions["cluster"].apply(lambda x: str(x) == str(cl))
            ]
            render_promotions_for_cluster(cl, cluster_rules)
else:
    st.warning("Cluster promotions file not found or missing a cluster column — "
               "campaigns cannot be displayed.", icon="⚠️")

# =========================================================================== #
# 5. CONCLUSION & RECOMMENDATIONS
# =========================================================================== #
st.header("5 · Conclusion & Recommendations")
st.markdown(
    """
    <div class="section-card">
    By replacing blanket promotions with <b>segment-specific, association-rule-driven
    campaigns</b>, the business can spend its marketing budget where it actually
    converts. Each segment receives offers built around products its members already
    buy together, which:
    </div>
    """,
    unsafe_allow_html=True,
)

rc1, rc2, rc3 = st.columns(3)
rc1.success("**Increases basket size** by bundling complementary, high-lift products "
            "customers are already inclined to buy.", icon="📈")
rc2.success("**Improves retention** through relevant offers and loyalty incentives "
            "aimed at the highest-value households.", icon="🤝")
rc3.success("**Protects margin** by avoiding deep, untargeted discounts and focusing "
            "spend on responsive segments.", icon="💶")

st.markdown(
    """
    **Next steps:** run the recommended campaigns as controlled A/B tests, measure the
    uplift in basket size and redemption rate per segment, and feed the results back
    into the pipeline to refine both the clusters and the rules over time.
    """
)

st.markdown("---")
with st.expander("✅ Deliverable verification — cluster assignments (first 10 rows)"):
    if assignments is not None:
        st.caption(
            f"The deliverable maps every customer to a segment "
            f"({len(assignments):,} rows, "
            f"{assignments['customer_id'].nunique():,} unique customers)."
        )
        st.dataframe(assignments.head(10), use_container_width=True, hide_index=True)
    else:
        st.warning("Cluster assignments file not found in the outputs folder.", icon="⚠️")
