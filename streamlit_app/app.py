import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

# --- PROJECT PATHS ---
# Set up paths for model and threshold artifacts, using parent directory of app.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_pipeline_lgbm_optuna.pkl"
THRESHOLD_PATH = MODELS_DIR / "threshold.json"

# --- LOAD PIPELINE AND THRESHOLD ---
# Load the trained pipeline object (includes all preprocessing and model)
pipe = joblib.load(MODEL_PATH)
preprocess = pipe.named_steps["preprocess"]
model = pipe.named_steps["model"]

# Load classification threshold if available (otherwise default to 0.5)
threshold = 0.5
if THRESHOLD_PATH.exists():
    threshold = float(json.loads(THRESHOLD_PATH.read_text())["threshold"])

# --- STREAMLIT PAGE CONFIG ---
st.set_page_config(page_title="Bank Churn Predictor", page_icon="📉", layout="centered")
st.title("Bank Churn Predictor")
st.caption("Enter customer attributes to estimate churn probability.")

# --- INPUT FORM ---
# All inputs are set to lowercase column names to match preprocessing
with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input("Credit score", min_value=0, max_value=1000, value=650, step=1)
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        tenure = st.number_input("Tenure (years)", min_value=0, max_value=20, value=5, step=1)
        balance = st.number_input("Balance", min_value=0.0, max_value=2_000_000.0, value=100000.0, step=1000.0)

    with col2:
        estimated_salary = st.number_input("Estimated salary", min_value=0.0, max_value=2_000_000.0, value=120000.0, step=1000.0)
        country = st.selectbox("Country", options=["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", options=["Male", "Female"])
        products_number = st.selectbox("Number of products", options=[1, 2, 3, 4], index=0)
        credit_card = st.selectbox("Has credit card", options=["No", "Yes"])
        active_member = st.selectbox("Active member", options=["No", "Yes"])

    submitted = st.form_submit_button("Predict")

# --- HELPER FUNCTION ---
def to_bool01(x):
    """Convert Yes/No etc. to 1/0 for features like credit_card and active_member."""
    return 1 if str(x).lower() in ["yes", "y", "true", "1"] else 0

# --- BUILD INPUT DATA FOR PREDICTION ---
input_row = pd.DataFrame([{
    "credit_score": credit_score,
    "age": age,
    "tenure": tenure,
    "balance": balance,
    "estimated_salary": estimated_salary,
    "country": country,
    "gender": gender,
    "products_number": int(products_number),
    "credit_card": to_bool01(credit_card),
    "active_member": to_bool01(active_member),
}])

# --- PREDICTION AND EXPLANATION ---
if submitted:
    # Predict churn probability using saved pipeline
    proba = pipe.predict_proba(input_row)[0, 1]
    decision = "High Risk" if proba >= threshold else "Low Risk"
    
    # Display prediction results
    st.subheader("Prediction")
    st.metric(label="Churn Probability", value=f"{proba*100:.1f}%")
    st.write(f"Decision at threshold {threshold:.2f}: {decision}")

    # --- SHAP BASED EXPLANATION ---
    try:
        # Preprocess the row for SHAP analysis
        Xt = preprocess.transform(input_row)
        try:
            feat_names = preprocess.get_feature_names_out()
        except Exception:
            feat_names = [f"f{i}" for i in range(Xt.shape[1])]
        Xdf = pd.DataFrame(Xt, columns=feat_names)

        # Use TreeExplainer for LightGBM model explanations
        explainer = shap.TreeExplainer(model)
        sv = explainer(Xdf, check_additivity=False)

        # Display a table of top SHAP contributions (absolute values, ranked)
        st.subheader("Top reasons")
        shap_vals = sv.values[0]
        contrib = pd.Series(shap_vals, index=feat_names).abs().sort_values(ascending=False).head(10)
        st.dataframe(contrib.rename("abs_SHAP").to_frame().style.format({"abs_SHAP": "{:.4f}"}))

        # Show horizontal bar graph of SHAP contributions
        fig, ax = plt.subplots(figsize=(7, 4))
        contrib.sort_values().plot(kind="barh", ax=ax, color="#FF7F50")
        ax.set_title("Top 10 SHAP contributions (abs)")
        ax.set_xlabel("abs(SHAP value)")
        st.pyplot(fig)

    except Exception as e:
        st.info(f"SHAP explanation unavailable: {e}")