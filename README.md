# Customer Segmentation — Machine Learning II (NOVA IMS)

Interactive customer-segmentation project. K-Means clusters the customer base on
demographic and lifetime-spend behaviour, and FP-Growth market basket analysis
mines product-association rules used to design a targeted campaign per segment.

The Streamlit app is the final deliverable and presents all results interactively.

## Project structure

```
.
├── app.py                       # Streamlit presentation app (the deliverable)
├── main.py                      # Runs the full pipeline end-to-end
├── README.md
├── requirements.txt
├── .streamlit/config.toml       # Pins a light theme for consistent rendering
├── src/                         # Versioned pipeline code (no code shown in the app)
│   ├── config.py                # Paths, reference year, feature lists, k settings
│   ├── preprocessing.py         # Cleaning + feature engineering (age, tenure, etc.)
│   ├── features.py              # Basket parsing, aggregation, merge
│   ├── clustering.py            # Scaling, elbow, silhouette, K-Means
│   ├── profiling.py             # Per-cluster profiles + assignment export
│   └── promotions.py            # FP-Growth association rules per cluster
└── outputs/                     # Artefacts consumed by the app
    ├── cluster_evaluation.png
    ├── cluster_profiles.csv
    ├── cluster_assignments.csv  # Required deliverable: customer_id, cluster
    └── cluster_promotions.csv
```

## Setup

Python 3.10+ is recommended. From the project root:

```bash
pip install -r requirements.txt
```

## Running the app (main deliverable)

The `outputs/` folder is already populated, so the app runs immediately:

```bash
streamlit run app.py
```

It opens in the browser (default http://localhost:8501). The app loads every file
defensively, so if an artefact is missing it shows a warning instead of crashing.

## Regenerating the artefacts (optional)

To rebuild everything from the raw data, place `customer_info.csv` and
`customer_basket.csv` in a `data/` folder and run:

```bash
python main.py
```

This regenerates all four files in `outputs/`, including `cluster_promotions.csv`.

## Deliverable

`outputs/cluster_assignments.csv` contains exactly two columns — `customer_id` and
`cluster` — and includes every customer in the dataset.
