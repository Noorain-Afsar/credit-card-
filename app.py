from __future__ import annotations

import pandas as pd
import streamlit as st

from credit_model import ensure_artifacts, load_dataset, predict_approval

st.set_page_config(page_title="Credit Card Approval Predictor", layout="wide")

st.title("Credit Card Approval Predictor")
st.write("Train multiple classification models, compare accuracy, and predict approval from user input.")

artifacts = ensure_artifacts()
dataset = load_dataset()

st.subheader("Model Accuracy Scores")
metrics_frame = pd.DataFrame(artifacts["metrics"]).sort_values(by="Accuracy", ascending=False)
st.dataframe(metrics_frame, use_container_width=True, hide_index=True)
st.caption(
    f"Best model: {artifacts['best_model_name']} with accuracy {artifacts['best_model_accuracy']:.4f}"
)

feature_columns = artifacts["feature_columns"]
input_frame = dataset[feature_columns]
categorical_columns = input_frame.select_dtypes(include="object").columns.tolist()
numeric_columns = [column for column in feature_columns if column not in categorical_columns]

st.subheader("Enter Applicant Details")

with st.form("credit_approval_form"):
    form_values: dict[str, object] = {}

    left_column, right_column = st.columns(2)
    for index, column in enumerate(feature_columns):
        container = left_column if index % 2 == 0 else right_column
        with container:
            if column in categorical_columns:
                options = sorted(input_frame[column].dropna().astype(str).unique().tolist())
                form_values[column] = st.selectbox(column, options=options)
            else:
                series = pd.to_numeric(input_frame[column], errors="coerce")
                default_value = float(series.median())
                min_value = float(series.min())
                max_value = float(series.max())
                form_values[column] = st.number_input(
                    column,
                    min_value=min_value,
                    max_value=max_value,
                    value=default_value,
                )

    submitted = st.form_submit_button("Predict Approval")

if submitted:
    prediction = predict_approval(form_values)
    st.subheader("Prediction Result")
    st.write(f"Decision: {prediction['label']}")
    st.write(f"Approval probability: {prediction['probability']:.2%}")