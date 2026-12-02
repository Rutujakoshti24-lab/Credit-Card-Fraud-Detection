"""Streamlit app: Credit Card Fraud Detection.

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src.config import BEST_MODEL_PATH, FEATURES, METRICS_PATH, FIG_DIR, TARGET
from src.predict import load_model

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")
st.caption("Classifies a transaction as **Fraud** or **Genuine** using machine learning.")

if not BEST_MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()


@st.cache_resource
def get_bundle():
    return load_model()


bundle = get_bundle()
model = bundle["model"]
st.sidebar.success(f"Model: {bundle['name']}")
threshold = st.sidebar.slider("Fraud threshold", 0.05, 0.95, 0.50, 0.05,
                              help="Lower = catch more fraud but more false alarms.")

tab1, tab2, tab3 = st.tabs(["🔍 Single transaction", "📁 Batch (CSV)", "📊 Model performance"])

# ---------- Single transaction ----------
with tab1:
    st.write("Enter the transaction details. V1–V28 are anonymised PCA features from the dataset.")
    c1, c2 = st.columns(2)
    time_val = c1.number_input("Time (seconds since first transaction)", 0.0, 200000.0, 50000.0)
    amount = c2.number_input("Amount", 0.0, 30000.0, 100.0)

    with st.expander("Advanced: V1 – V28 features", expanded=False):
        cols = st.columns(4)
        v = {}
        for i in range(1, 29):
            v[f"V{i}"] = cols[(i - 1) % 4].number_input(f"V{i}", value=0.0, format="%.4f", key=f"v{i}")

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([{"Time": time_val, **v, "Amount": amount}])[FEATURES]
        p = float(model.predict_proba(row)[0, 1])
        if p >= threshold:
            st.error(f"🚨 FRAUD  —  probability {p:.2%}")
        else:
            st.success(f"✅ GENUINE  —  fraud probability {p:.2%}")
        st.progress(min(p, 1.0))

# ---------- Batch ----------
with tab2:
    st.write("Upload a CSV with columns `Time, V1…V28, Amount` (an optional `Class` column is allowed).")
    up = st.file_uploader("Choose CSV", type="csv")
    if up:
        df = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            proba = model.predict_proba(df[FEATURES])[:, 1]
            df["Fraud_Probability"] = proba.round(4)
            df["Prediction"] = ["Fraud" if p >= threshold else "Genuine" for p in proba]
            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions", f"{len(df):,}")
            m2.metric("Flagged as fraud", f"{(df['Prediction'] == 'Fraud').sum():,}")
            m3.metric("Fraud rate", f"{(df['Prediction'] == 'Fraud').mean():.2%}")
            st.dataframe(df.sort_values("Fraud_Probability", ascending=False).head(500),
                         use_container_width=True)
            st.download_button("Download results", df.to_csv(index=False).encode(),
                               "fraud_predictions.csv", "text/csv")

# ---------- Performance ----------
with tab3:
    if METRICS_PATH.exists():
        st.subheader("Model comparison (test set)")
        st.dataframe(pd.read_csv(METRICS_PATH), use_container_width=True)
    for img, cap in [("01_eda.png", "Data overview"),
                     ("02_roc_pr_curves.png", "ROC and Precision-Recall curves"),
                     ("03_feature_importance.png", "Feature importance")]:
        if (FIG_DIR / img).exists():
            st.image(str(FIG_DIR / img), caption=cap)
