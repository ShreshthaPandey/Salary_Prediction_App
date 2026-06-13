import streamlit as st
import joblib
import numpy as np

# Page config
st.set_page_config(
    page_title="Salary Predictor",
    page_icon="💰",
    layout="centered"
)

# Load model
model = joblib.load("linearmodel.pkl")

# Header
st.markdown(
    "<h1 style='text-align: center;'>💰 Salary Prediction App</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Estimate your annual salary using experience and job rating</p>",
    unsafe_allow_html=True
)

st.divider()

# Input section
st.subheader("📌 Enter Employee Details")

col1, col2 = st.columns(2)

with col1:
    years = st.slider(
        "Years of Experience",
        min_value=0,
        max_value=30,
        value=1
    )

with col2:
    jobrate = st.slider(
        "Job Rating",
        min_value=0.0,
        max_value=5.0,
        value=3.5,
        step=0.1
    )

st.divider()

# Prediction button
predict = st.button(
    "🚀 Predict Salary",
    use_container_width=True
)

# Prediction logic
if predict:

    X = np.array([[years, jobrate]])

    prediction = model.predict(X)[0]

    st.balloons()

    st.success("Prediction Completed Successfully ")

    st.metric(
        label="Estimated Annual Salary",
        value=f"₹ {prediction:,.2f}"
    )

else:
    st.info(" Enter values and click **Predict Salary**")