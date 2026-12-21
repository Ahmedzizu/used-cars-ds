# Used Car Price Intelligence

**End-to-end machine learning system: from raw Craigslist listings to a working application.**
Benha University · Faculty of Computers & AI · Data Science course project (4th year, Scientific Computing).

Given the details of a used-car listing, the system predicts:

| Task | Target | Models |
|---|---|---|
| Regression | `price` (USD) | Linear Regression, Decision Tree, AdaBoost |
| Classification | `price_band` — cheap / mid / expensive (thresholds = 33rd/67th percentile of training prices) | Logistic Regression, Decision Tree, AdaBoost |
| Clustering | market segment (specifications only, no price) | K-Means++ (vs random init), Agglomerative / hierarchical |

It ships as a **Streamlit app** (manual entry, CSV batch prediction, data exploration, model comparison, segment view)
and a **REST API** (FastAPI), both loading the same saved pipelines. Bonus challenges: Explainable AI (SHAP),
REST API, Docker, automatic model selection, dynamic decision threshold.

---

## 1. Dataset

- **Source:** Kaggle — *Used Cars Dataset* by Austin Reese (`austinreese/craigslist-carstrucks-data`), Craigslist vehicle
  listings in the USA. Version downloaded 2026-12-21: **295,451 rows × 41 columns**, posting dates 30 Sep – 3 Nov 2026.
- **License / access:** public Kaggle dataset, used here for education only. No personal data is used (VIN, URLs,
  street addresses and free-text descriptions are dropped).
- **Working sample:** a reproducible random sample of **50,000 rows** (`random_state=42`), cleaned to **39,741 cars**,
  split 80/20 into **31,792 train / 7,949 test**.
- **Prediction time:** when a listing is posted — only fields a seller fills in are used as inputs.

| Input feature | Meaning |
|---|---|
| `year`, `odometer` | model year, mileage (miles) |
| `manufacturer`, `model` | brand, free-text model name |
| `condition`, `cylinders`, `fuel`, `title_status`, `transmission`, `drive`, `type`, `paint_color` | optional listing fields |
| `state`, `lat`, `long` | location |
| `seller_type` | dealer / owner |
| `image_count` | number of photos in the ad |

**Limitations:** Craigslist prices are asking prices (not sale prices) and noisy; dealers fill fields inconsistently;
the data covers ~5 weeks in the US only; classic cars (< 1980) are out of scope.

## 2. Project structure

```
used-cars-ds/
├── data/
│   ├── raw/            vehicles.csv (downloaded, not in git)
│   ├── interim/        vehicles_sample_50k.csv
│   ├── processed/      vehicles_clean.csv, train.csv, test.csv, cleaning_audit.csv
│   └── samples/        sample CSV inputs for the app / API (incl. messy edge cases)
├── notebooks/
│   ├── 01_data_overview.ipynb      02_preprocessing.ipynb   03_eda.ipynb
│   ├── 04_regression.ipynb         05_classification.ipynb  06_clustering.ipynb
│   ├── 07_explainability.ipynb
│   └── experiments/  E01 … E09
├── src/                reusable code (config, cleaning, preprocessing pipeline, models, training, inference, SHAP)
├── models/             trained pipelines (.joblib) + metadata (.json)
├── reports/            figures/ (interactive .html + .png), results/ (experiment & model tables .csv)
├── app/app.py          Streamlit application
├── api/main.py         FastAPI REST API
├── tests/              pytest: validation, models, API
├── docs/               project log + team guide (HTML)
├── Dockerfile, docker-compose.yml
└── requirements.txt (full) / requirements-app.txt (runtime only)
```

## 3. Setup

Python 3.12 recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Get the data
```bash
mkdir -p data/raw
curl -L -o data/raw/craigslist.zip https://www.kaggle.com/api/v1/datasets/download/austinreese/craigslist-carstrucks-data
unzip data/raw/craigslist.zip -d data/raw          # -> data/raw/vehicles.csv
```
(or download it manually from Kaggle and put `vehicles.csv` in `data/raw/`).

> The 50k sample, processed data and trained models are included in the repository, so the **app runs without
> downloading the raw data or retraining**.

## 4. Reproduce the analysis and training

Run the notebooks in this order (each one saves what the next needs):

| Step | Notebook | Produces |
|---|---|---|
| 1 | `01_data_overview` | `data/interim/vehicles_sample_50k.csv` |
| 2 | `02_preprocessing` | cleaned data, train/test split, price-band thresholds |
| 3 | `03_eda` | 13 analytical questions, insights |
| 4 | `experiments/E01–E05` | missing values, outliers, scaling, features, PCA → final preprocessing |
| 5 | `04_regression`, `05_classification` | tuned models in `models/`, automatic best-model selection |
| 6 | `06_clustering` | K-Means++ pipeline, segment profiles, dendrogram |
| 7 | `experiments/E06–E09` | tuning, ensemble, initialisation, clustering comparison |
| 8 | `07_explainability` | SHAP global / local explanations |

```bash
python scripts/make_samples.py      # sample CSV inputs in data/samples/
pytest -q                           # tests
```

## 5. Run the application

```bash
streamlit run app/app.py            # -> http://localhost:8501
```
Pages: Overview · Explore data · Predict one car (with SHAP explanation) · Batch prediction (CSV upload + download) ·
Market segments · Models & experiments (incl. threshold explorer).

Direct links for a demo: `?page=predict&demo=1` (predicts the example car) and `?page=batch&demo=1`
(runs `data/samples/sample_messy.csv`). Other pages: `?page=explore`, `?page=segments`, `?page=models`.

## 6. REST API

```bash
uvicorn api.main:app --port 8000    # docs: http://localhost:8000/docs
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" \
     -d '[{"year": 2018, "manufacturer": "ford", "model": "f-150", "odometer": 60000, "type": "pickup"}]'
curl -X POST "http://localhost:8000/predict/csv" -F "file=@data/samples/sample_messy.csv"
```

## 7. Docker

```bash
docker compose up --build           # app on :8501, API on :8000
```

## 8. Results (test set, 7,949 cars — models were selected by 5-fold CV, not by these numbers)

| Regression | CV RMSE | Test RMSE | Test MAE | R² |
|---|---|---|---|---|
| **AdaBoost** (selected) | 9,205 | 9,334 | 5,723 | 0.646 |
| Decision Tree | 9,615 | 9,792 | 5,445 | 0.611 |
| Linear Regression (log price) | 9,753 | 9,520 | 4,763 | 0.632 |

| Classification (macro avg.) | CV F1 | Accuracy | F1 | Specificity | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.782 | 0.785 | 0.785 | 0.893 | 0.918 |
| AdaBoost | 0.750 | 0.750 | 0.753 | 0.875 | 0.895 |
| Decision Tree | 0.731 | 0.745 | 0.745 | 0.873 | 0.878 |

Clustering: K-Means++ with k = 4 segments (silhouette ≈ 0.19 — car specifications form a continuum);
Ward linkage is the only balanced hierarchical alternative (silhouette 0.153 on the same 5,000 cars).
Full analysis: `notebooks/`, experiment tables: `reports/results/`, team documentation: `docs/`.

**Technical report:** [`reports/report.pdf`](reports/report.pdf) (source: `reports/report.html`; charts exported with
`python scripts/export_report_figures.py`).

## 9. Team

| Student Name | Section | Student Code | Grade |
|---|---|---|---|
| Abdelrahman Mohamed Mahmoud Elsayed | | | |
| Ammar Tarek Salama Mohamed | | | |
| Ammar Yasser Anwar Hamed | | | |
| Ali Abdeltawab Abdelrahman Suleiman | | | |
| Ahmed Abdellatif Abdelaziz | | | |
| Ibrahim Ashraf Ibrahim | | | |
| Ahmed Mohamed Ibrahim Mohamed | | | |
