# Used Cars — End-to-End ML System (Project Plan)

Benha University · FCAI · 4th Year · Data Science Group Project · Team of 7

## Idea
One used-cars dataset, three tasks:

| Task | Target | Models |
|---|---|---|
| Regression | `price` | Linear Regression, Decision Tree Regressor, AdaBoost Regressor |
| Classification | `price_band` (cheap / mid / expensive, derived from price) | Logistic Regression, Decision Tree Classifier, AdaBoost Classifier |
| Clustering | vehicle segments (no price / band in inputs) | K-Means++ (vs random init), Agglomerative (dendrogram, linkages) |

Leakage rule: `price_band` is built from `price`, so neither can be an input for the other task or for clustering.

## Dataset
- Chosen: **Craigslist Used Cars** (Kaggle, Austin Reese) — ~426k rows, 26 cols, ~1.4GB CSV. Work on a reproducible random sample of ~50k rows (fixed seed). Document source, license, column meanings, limitations.
- Rejected: Car Features & MSRP (new-car prices, not used), US Used Cars / CarGurus (3M rows, ~10GB, too heavy).
- Status: `data/raw/craigslist.zip` is incomplete/corrupt → re-download.

## Steps
1. **Data**: download, document, first audit.
2. **Preprocessing**: missing values, duplicates, invalid records, types, outliers (IQR / Z-score), encoding, scaling, new features (e.g. car age), feature selection, PCA. Everything in one `Pipeline` + `ColumnTransformer`, fit on train only. Record dataset size before/after.
3. **EDA**: ≥10 questions, ≥5 insights. Plots: line, area, histogram, bar, pie, box, scatter, bubble (Plotly). Before vs after preprocessing.
4. **Models**: the 6 algorithms above with their required plots (pred vs actual, residuals, confusion matrix, ROC, tree plot, elbow, silhouette, dendrogram).
5. **Experiments** (same split, change one thing at a time, 5-fold CV, held-out test set):

| ID | Comparison | Model(s) | Metric |
|---|---|---|---|
| E01 | Missing values: mean vs median / mode (vs other) | Linear Reg | RMSE, R² |
| E02 | Outliers: treat (IQR/Z) vs keep | Linear Reg | RMSE, R² |
| E03 | No scaling vs Standard vs Min-Max | Linear / Logistic | RMSE / F1 |
| E04 | Original vs engineered/selected features | Linear Reg | RMSE, R² |
| E05 | With vs without PCA | one model | RMSE / F1 |
| E06 | Default vs tuned (GridSearch/RandomizedSearch) | supervised models | RMSE / F1 |
| E07 | Single tree vs AdaBoost | Tree, AdaBoost | RMSE / F1 |
| E08 | K-Means random vs K-Means++ (repeated runs) | K-Means | Silhouette, inertia |
| E09 | K-Means++ vs Hierarchical | both | Silhouette, DB, CH |

   Also report train/inference time, model size, seeds. Winners go into the final pipeline.
6. **App (Streamlit)**: overview + EDA view, manual input + CSV batch upload, price / band + probability / cluster, model selection + comparison view, input validation & clear errors, export results, load saved models (no retraining).
7. **Bonus (pick 3)**: e.g. SHAP, REST API (FastAPI), Docker, dynamic threshold, auto model selection.
8. **Delivery**: public GitHub repo, README + requirements.txt, PDF report (cover + team table: Name / Section / Code / Grade empty), sample CSVs, demo video, ZIP.

## Build order (files)
1. Environment: `venv` + `requirements.txt` ✔
2. `notebooks/01_data_overview.ipynb` ✔ · `02_preprocessing` ✔ · `03_eda` ✔
3. `notebooks/02_eda.ipynb` — 10 questions, Plotly
4. `src/preprocessing.py` — split train/test first, then Pipeline + ColumnTransformer (fit on train only)
5. `notebooks/03_regression.ipynb`, `04_classification.ipynb`, `05_clustering.ipynb`
6. `notebooks/experiments/E01…E09`
7. Save models (`models/*.joblib`) → `app/` Streamlit
8. Bonus: XAI (SHAP), REST API (FastAPI), Docker
9. README + requirements + PDF report
10. New public GitHub repo + push (only after user's go-ahead)

## Repo layout
```
data/raw, data/interim (50k sample), data/processed   notebooks/ (+ experiments/)   src/   models/
reports/figures            app/                          tests/   docs/
```

## Open items
- [ ] Re-download dataset
- [ ] Team member names, sections, codes
- [ ] Register idea in the team sheet (team leader)
