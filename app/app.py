"""Used Car Price Intelligence — Streamlit application.

Run from the project root:   streamlit run app/app.py

Every prediction goes through:  input validation -> saved preprocessing pipeline -> saved model.
Nothing is retrained when the app starts; models are loaded from models/*.joblib.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.inference import CarPricePredictor, known_categories, validate_records  # noqa: E402
from src.models import load_meta, load_model  # noqa: E402

st.set_page_config(page_title="Used Car Price Intelligence", page_icon="🚗", layout="wide")

PRETTY = {"linear_regression": "Linear Regression", "decision_tree_regressor": "Decision Tree",
          "adaboost_regressor": "AdaBoost", "logistic_regression": "Logistic Regression",
          "decision_tree_classifier": "Decision Tree", "adaboost_classifier": "AdaBoost"}
BAND_COLORS = {"cheap": "#2e9e6b", "mid": "#e0a526", "expensive": "#d64545"}


# ============================================================== cached loaders
@st.cache_resource(show_spinner="Loading trained models ...")
def get_predictor():
    return CarPricePredictor()


@st.cache_data(show_spinner=False)
def get_train():
    return pd.read_csv(C.TRAIN_FILE, low_memory=False)


@st.cache_data(show_spinner=False)
def get_test():
    return pd.read_csv(C.TEST_FILE, low_memory=False)


@st.cache_data(show_spinner=False)
def read_result(name):
    p = C.RESULTS_DIR / name
    return pd.read_csv(p, index_col=0) if p.exists() else None


@st.cache_resource(show_spinner=False)
def get_explainer(model_name):
    from src.explain import make_explainer
    return make_explainer(get_predictor().regressors[model_name], get_train()[C.INPUT_COLUMNS])


def models_ready() -> bool:
    return (C.MODELS_DIR / "model_summary.json").exists() and (C.MODELS_DIR / "kmeans_pipeline.joblib").exists()


# ============================================================== pages
def page_overview():
    st.title("🚗 Used Car Price Intelligence")
    st.markdown("""
An end-to-end machine-learning system built on **Craigslist used-car listings** (USA, Sep–Nov 2026).
Given the details of a listing it answers three questions:

| Task | Question | Models |
|---|---|---|
| **Regression** | What is a fair **price** for this car? | Linear Regression · Decision Tree · AdaBoost |
| **Classification** | Is it **cheap / mid / expensive**? (+ probabilities) | Logistic Regression · Decision Tree · AdaBoost |
| **Clustering** | Which **market segment** does it belong to? | K-Means++ (assignment) · Hierarchical (analysis) |

**Intended users:** buyers checking whether an ad is fairly priced, private sellers choosing a price, and small
dealers screening many listings at once (CSV upload).
""")
    s = get_predictor().summary
    t = get_train()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training cars", f"{len(t):,}")
    c2.metric("Test cars", f"{len(get_test()):,}")
    c3.metric("Best regressor (CV)", PRETTY[s["best_regressor"]])
    c4.metric("Best classifier (CV)", PRETTY[s["best_classifier"]])
    lo, hi = s["band_thresholds"]
    st.info(f"Price bands (learned from training prices): **cheap** ≤ ${lo:,.0f} < **mid** ≤ ${hi:,.0f} < **expensive**")
    st.subheader("How a prediction is made")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
  a [label="New record\\n(form or CSV)"]; b [label="Input validation\\n(types, ranges, categories)"];
  c [label="Feature engineering\\n(car_age, model_base, ...)"]; d [label="Saved preprocessing\\n(impute, cap, scale, one-hot)"];
  e [label="Trained model\\n(.joblib)"]; f [label="Price · Band + probability\\n· Segment"];
  a -> b -> c -> d -> e -> f; }""")
    st.caption("Data source: Kaggle — 'Used Cars Dataset' (Craigslist), Austin Reese. 50,000-row random sample, cleaned to "
               f"{len(t) + len(get_test()):,} cars. Educational use.")


def page_explore():
    st.title("📊 Explore the data")
    t = get_train().copy()
    t["car_age"] = C.REFERENCE_YEAR - t["year"]
    with st.sidebar:
        st.markdown("### Filters")
        makers = st.multiselect("Manufacturer", sorted(t.manufacturer.dropna().unique()), placeholder="all")
        types = st.multiselect("Body type", sorted(t.type.dropna().unique()), placeholder="all")
        yr = st.slider("Model year", int(t.year.min()), int(t.year.max()), (1995, int(t.year.max())))
    f = t[t.year.between(*yr)]
    if makers:
        f = f[f.manufacturer.isin(makers)]
    if types:
        f = f[f.type.isin(types)]
    if f.empty:
        st.warning("No cars match these filters.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cars", f"{len(f):,}")
    c2.metric("Median price", f"${f.price.median():,.0f}")
    c3.metric("Median age", f"{f.car_age.median():.0f} years")
    c4.metric("Median odometer", f"{f.odometer.median():,.0f} mi")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(f, x="price", nbins=80, title="Price distribution",
                                labels={"price": "Price (USD)"}), use_container_width=True)
    dep = f[f.car_age <= 30].groupby("car_age").price.median().reset_index()
    b.plotly_chart(px.line(dep, x="car_age", y="price", markers=True, title="Median price by age",
                           labels={"car_age": "Age (years)", "price": "Median price (USD)"}), use_container_width=True)
    a, b = st.columns(2)
    top = f.manufacturer.value_counts().head(12).reset_index()
    a.plotly_chart(px.bar(top, x="manufacturer", y="count", title="Listings by manufacturer"), use_container_width=True)
    order = ["salvage", "fair", "good", "excellent", "like new", "new"]
    b.plotly_chart(px.box(f.dropna(subset=["condition"]), x="condition", y="price", points=False,
                          category_orders={"condition": order}, title="Price by condition"), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.pie(f, names="price_band", title="Price bands", color="price_band",
                          color_discrete_map=BAND_COLORS), use_container_width=True)
    s = f.dropna(subset=["odometer"]).query("odometer < 400000")
    b.plotly_chart(px.scatter(s.sample(min(3000, len(s)), random_state=1), x="odometer", y="price", color="type",
                              opacity=0.5, title="Price vs odometer"), use_container_width=True)
    with st.expander("Summary statistics"):
        st.dataframe(f[["price", "year", "odometer", "car_age", "lat", "long", "image_count"]].describe().T.round(1))
    figs = sorted(C.FIGURES_DIR.glob("03_*.html"))
    if figs:
        with st.expander(f"All EDA charts from the notebook ({len(figs)})"):
            pick = st.selectbox("Chart", [p.stem for p in figs])
            st.components.v1.html((C.FIGURES_DIR / f"{pick}.html").read_text(), height=560, scrolling=True)


def model_pickers(key):
    p = get_predictor()
    c1, c2 = st.columns(2)
    regs = list(p.regressors)
    clfs = list(p.classifiers)
    r = c1.selectbox("Regression model", regs, index=regs.index(p.best_regressor), key=f"r{key}",
                     format_func=lambda n: PRETTY[n] + (" ⭐ best" if n == p.best_regressor else ""))
    c = c2.selectbox("Classification model", clfs, index=clfs.index(p.best_classifier), key=f"c{key}",
                     format_func=lambda n: PRETTY[n] + (" ⭐ best" if n == p.best_classifier else ""))
    return r, c


def page_predict():
    st.title("🔮 Predict one car")
    known = known_categories()
    opts = lambda col: ["(unknown)"] + known.get(col, [])  # noqa: E731
    reg, clf = model_pickers("one")
    with st.form("car"):
        c1, c2, c3 = st.columns(3)
        manufacturer = c1.selectbox("Manufacturer *", known.get("manufacturer", []),
                                    index=known.get("manufacturer", ["ford"]).index("ford") if "ford" in known.get("manufacturer", []) else 0)
        model = c1.text_input("Model (free text)", "f-150 xlt")
        year = c1.number_input("Model year *", min_value=1900, max_value=2030, value=2018)
        odometer = c1.number_input("Odometer (miles, 0 = unknown)", min_value=0, max_value=5_000_000, value=60000, step=1000)
        condition = c2.selectbox("Condition", opts("condition"))
        cylinders = c2.selectbox("Cylinders", opts("cylinders"))
        fuel = c2.selectbox("Fuel", opts("fuel"))
        transmission = c2.selectbox("Transmission", opts("transmission"))
        title_status = c2.selectbox("Title status", opts("title_status"))
        drive = c3.selectbox("Drive", opts("drive"))
        type_ = c3.selectbox("Body type", opts("type"))
        paint = c3.selectbox("Paint color", opts("paint_color"))
        state = c3.selectbox("State", opts("state"))
        seller = c3.selectbox("Seller type", opts("seller_type"))
        image_count = c3.slider("Photos in the ad", 0, 24, 12)
        go_ = st.form_submit_button("Predict", type="primary", use_container_width=True)
    go_ = go_ or st.query_params.get("demo") == "1"     # demo link: predict the pre-filled example car
    if not go_:
        return
    nz = lambda v: None if v == "(unknown)" else v  # noqa: E731
    rec = pd.DataFrame([{
        "year": year, "odometer": odometer or None, "manufacturer": manufacturer, "model": model or None,
        "condition": nz(condition), "cylinders": nz(cylinders), "fuel": nz(fuel), "title_status": nz(title_status),
        "transmission": nz(transmission), "drive": nz(drive), "type": nz(type_), "paint_color": nz(paint),
        "state": nz(state), "seller_type": nz(seller), "lat": None, "long": None, "image_count": image_count}])
    res = get_predictor().predict(rec, reg, clf).iloc[0]
    if res.status != "ok":
        st.error(f"Cannot predict: {res.errors}")
        return
    if res.warnings:
        st.caption("ℹ️ " + res.warnings)
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Predicted price · {PRETTY[reg]}", f"${res.predicted_price:,.0f}")
    c2.metric(f"Price band · {PRETTY[clf]}", res.predicted_band.upper(),
              f"{max(res[f'prob_{b}'] for b in C.PRICE_BANDS):.0%} confidence", delta_color="off")
    c3.metric("Market segment (K-Means++)", res.cluster_name)
    probs = pd.DataFrame({"band": C.PRICE_BANDS, "probability": [res[f"prob_{b}"] for b in C.PRICE_BANDS]})
    a, b = st.columns(2)
    a.plotly_chart(px.bar(probs, x="band", y="probability", color="band", color_discrete_map=BAND_COLORS,
                          range_y=[0, 1], title="Class probabilities"), use_container_width=True)
    # Bonus: explain the price prediction
    with b:
        st.markdown("**Why this price? (SHAP explanation)**")
        try:
            with st.spinner("Explaining ..."):
                from src.explain import explain_one
                ex = get_explainer(reg)
                X = validate_records(rec).data
                top = explain_one(ex, X, top=8)
            top["direction"] = np.where(top.contribution > 0, "raises price", "lowers price")
            fig = px.bar(top[::-1], x="contribution", y="feature", color="direction", orientation="h",
                         hover_data=["value"], color_discrete_map={"raises price": "#2e9e6b", "lowers price": "#d64545"},
                         labels={"contribution": f"Contribution ({ex['unit']})"})
            fig.update_layout(height=330, margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:  # explanation is a bonus - never break the prediction
            st.caption(f"Explanation unavailable for this model: {e}")
    prof = pd.DataFrame(get_predictor().cluster_meta["profiles"])
    with st.expander("Segment profiles (for comparison)"):
        st.dataframe(prof, use_container_width=True, hide_index=True)


def page_batch():
    st.title("📁 Batch prediction (CSV)")
    st.markdown(f"""
Upload a CSV with one car per row. Required columns: **{', '.join(C.REQUIRED_INPUTS)}**.
Optional: {', '.join(c for c in C.INPUT_COLUMNS if c not in C.REQUIRED_INPUTS)}.
Columns can be in any order; unknown columns are ignored; empty cells are imputed.
""")
    samples = sorted(C.SAMPLES_DIR.glob("*.csv")) if C.SAMPLES_DIR.exists() else []
    if samples:
        cols = st.columns(len(samples))
        for col, s in zip(cols, samples):
            col.download_button(f"⬇ {s.name}", s.read_bytes(), s.name, "text/csv")
    reg, clf = model_pickers("batch")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is None and st.query_params.get("demo") == "1" and (C.SAMPLES_DIR / "sample_messy.csv").exists():
        up = C.SAMPLES_DIR / "sample_messy.csv"           # demo link: run the messy sample file directly
        st.info("Demo mode: showing results for data/samples/sample_messy.csv")
    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read this file as CSV: {e}")
        return
    if df.empty:
        st.error("The file has no rows.")
        return
    if len(df) > 50_000:
        st.error("Please upload at most 50,000 rows at a time.")
        return
    try:
        res = get_predictor().predict(df, reg, clf)
    except ValueError as e:
        st.error(str(e))
        return
    for m in res.attrs.get("messages", []):
        st.warning(m)
    ok = (res.status == "ok").sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(res))
    c2.metric("Predicted", int(ok))
    c3.metric("Rejected (see 'errors')", int(len(res) - ok))
    show = ["status", "predicted_price", "predicted_band", "prob_cheap", "prob_mid", "prob_expensive", "cluster_name",
            "errors", "warnings"] + C.INPUT_COLUMNS
    st.dataframe(res[show], use_container_width=True, height=420)
    buf = io.StringIO()
    res[show].to_csv(buf, index=False)
    st.download_button("⬇ Download results CSV", buf.getvalue(), "predictions.csv", "text/csv", type="primary")
    if ok:
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(res[res.status == "ok"], x="predicted_price", title="Predicted prices"),
                       use_container_width=True)
        b.plotly_chart(px.pie(res[res.status == "ok"], names="cluster_name", title="Segments in this file"),
                       use_container_width=True)


def page_clusters():
    st.title("🧩 Market segments (clustering)")
    meta = get_predictor().cluster_meta
    st.markdown(f"""
K-Means++ with **k = {meta['k']}** on specification features only
(`{', '.join(meta['features_num'] + meta['features_cat'])}`) — price was **not** used.
Price is shown afterwards to interpret the segments.
""")
    prof = pd.DataFrame(meta["profiles"])
    st.dataframe(prof, use_container_width=True, hide_index=True)
    a, b = st.columns(2)
    try:
        cmap = load_model("cluster_map")
        vis = cmap["sample"]
        st.plotly_chart(px.scatter(vis, x="PC1", y="PC2", color="segment", opacity=0.55, hover_data=["car_age", "price"],
                                   title="Segments projected to 2-D with PCA (6,000 training cars)"),
                        use_container_width=True)
        a.plotly_chart(px.box(vis, x="segment", y="price", color="segment", points=False,
                              title="Price by segment").update_layout(showlegend=False).update_yaxes(range=[0, 80000]),
                       use_container_width=True)
    except FileNotFoundError:
        pass
    ksel = read_result("06_k_selection.csv")
    if ksel is not None:
        b.plotly_chart(px.line(ksel.reset_index(), x="k", y="silhouette", markers=True, title="Silhouette by k"),
                       use_container_width=True)
    png = C.FIGURES_DIR / "06_dendrogram.png"
    if png.exists():
        st.image(str(png), caption="Hierarchical clustering dendrogram (Ward, 5,000-car subset)")
    for f, title in [("06_linkage_comparison.csv", "Linkage comparison (hierarchical)"),
                     ("E09_clustering_comparison.csv", "E09 · K-Means++ vs hierarchical"),
                     ]:
        r = read_result(f)
        if r is not None:
            st.markdown(f"**{title}**")
            st.dataframe(r, use_container_width=True)


def page_models():
    st.title("🏆 Model comparison & experiments")
    tab1, tab2, tab3, tab4 = st.tabs(["Regression", "Classification", "Threshold explorer", "Experiments E01–E09"])
    with tab1:
        r = read_result("04_regression_test.csv")
        if r is not None:
            st.markdown("**Test-set results** (the model marked ⭐ was chosen by 5-fold CV RMSE, not by these numbers)")
            st.dataframe(r.style.highlight_min(subset=["RMSE", "MAE", "MSE"], color="#d8f0e3")
                         .highlight_max(subset=["R2"], color="#d8f0e3"), use_container_width=True)
            st.plotly_chart(px.bar(r.reset_index(), x="model", y=["RMSE", "MAE"], barmode="group",
                                   title="Error in USD (lower is better)"), use_container_width=True)
        t = read_result("04_regression_tuning.csv")
        if t is not None:
            st.markdown("**Tuning (5-fold CV on training data)**")
            st.dataframe(t, use_container_width=True)
        for img in ["04_pred_vs_actual", "04_residuals"]:
            p = C.FIGURES_DIR / f"{img}.html"
            if p.exists():
                st.components.v1.html(p.read_text(), height=480, scrolling=True)
    with tab2:
        r = read_result("05_classification_test.csv")
        if r is not None:
            st.markdown("**Test-set results** (macro averages)")
            st.dataframe(r.style.highlight_max(subset=["Accuracy", "F1", "ROC_AUC"], color="#d8f0e3"),
                         use_container_width=True)
        t = read_result("05_classification_tuning.csv")
        if t is not None:
            st.dataframe(t, use_container_width=True)
        for img in ["05_confusion_matrices", "05_roc_curves"]:
            p = C.FIGURES_DIR / f"{img}.html"
            if p.exists():
                st.components.v1.html(p.read_text(), height=480, scrolling=True)
    with tab3:
        threshold_explorer()
    with tab4:
        experiments_view()


def threshold_explorer():
    """Bonus: dynamic decision threshold for 'expensive vs rest' on the labelled test set."""
    st.markdown("Move the threshold on **P(expensive)** and see how precision, recall and the confusion matrix change "
                "on the **labelled test set**.")
    p = get_predictor()
    clfs = list(p.classifiers)
    name = st.selectbox("Classifier", clfs, index=clfs.index(p.best_classifier), format_func=PRETTY.get)
    thr = st.slider("Threshold", 0.05, 0.95, 0.50, 0.05)
    test = get_test()
    model = p.classifiers[name]
    proba = model.predict_proba(test[C.INPUT_COLUMNS])[:, list(model.classes_).index("expensive")]
    actual = (test.price_band == "expensive").values
    pred = proba >= thr
    tp, fp = int((pred & actual).sum()), int((pred & ~actual).sum())
    fn, tn = int((~pred & actual).sum()), int((~pred & ~actual).sum())
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn)
    spec = tn / (tn + fp)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{prec:.3f}")
    c2.metric("Recall (sensitivity)", f"{rec:.3f}")
    c3.metric("Specificity", f"{spec:.3f}")
    c4.metric("Flagged as expensive", f"{tp + fp:,}")
    cm = np.array([[tn, fp], [fn, tp]])
    fig = go.Figure(go.Heatmap(z=cm, x=["pred: not expensive", "pred: expensive"], y=["actual: not expensive", "actual: expensive"],
                               text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=330, title=f"Confusion matrix at threshold {thr:.2f}")
    st.plotly_chart(fig, use_container_width=True)


def experiments_view():
    names = {"E01_missing_values.csv": "E01 · Missing values", "E02_outliers.csv": "E02 · Outliers",
             "E03_scaling.csv": "E03 · Scaling", "E04_features.csv": "E04 · Features", "E05_pca.csv": "E05 · PCA",
             "E08_init_runs.csv": "E08 · K-Means initialisation (30 runs each)",
             "E09_clustering_comparison.csv": "E09 · K-Means++ vs hierarchical"}
    st.markdown("Each experiment changes **one factor** on the same 5 CV folds of the training set. "
                "Full analysis is in `notebooks/experiments/`. E06/E07 are in the Regression & Classification tabs.")
    for f, title in names.items():
        p = C.RESULTS_DIR / f
        if p.exists():
            with st.expander(title):
                df = pd.read_csv(p)
                if f.startswith("E08"):
                    df = df.groupby("init")[["inertia", "silhouette", "iterations", "time_s"]].agg(["mean", "std"]).round(3)
                st.dataframe(df, use_container_width=True)
                fig_name = f.replace(".csv", "")
                for fp in sorted(C.FIGURES_DIR.glob(f"{fig_name.split('_')[0]}_*.html"))[:2]:
                    st.components.v1.html(fp.read_text(), height=460, scrolling=True)


# ============================================================== router
PAGES = {"Overview": page_overview, "Explore data": page_explore, "Predict one car": page_predict,
         "Batch prediction (CSV)": page_batch, "Market segments": page_clusters, "Models & experiments": page_models}

if not models_ready():
    st.error("Trained models not found in `models/`. Run the notebooks 04, 05, 06 first (see README).")
    st.stop()
with st.sidebar:
    st.markdown("## 🚗 Used Car Price Intelligence")
    # A page can also be opened from a link, e.g. ?page=predict  (overview, explore, predict, batch, segments, models)
    slugs = dict(zip(["overview", "explore", "predict", "batch", "segments", "models"], PAGES))
    start = list(PAGES).index(slugs.get(st.query_params.get("page", ""), "Overview"))
    page = st.radio("Go to", list(PAGES), index=start, label_visibility="collapsed")
    st.divider()
PAGES[page]()
