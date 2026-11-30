
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide"
)

@st.cache_resource
def load_files():
    model = joblib.load("HDModel.sav")
    features = joblib.load("features.sav")
    return model, features

model, features = load_files()

st.title("❤️ Heart Disease Prediction System")
st.write("Enter the patient information below.")
st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Patient Information")

    age = st.number_input("Age", 1, 120, 58)
    cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
    chol = st.number_input("Cholesterol (chol)", 0, 700, 248)
    thalach = st.number_input("Maximum Heart Rate (thalach)", 0, 250, 122)
    exang = st.selectbox("Exercise-Induced Angina (exang)", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0, step=0.1)
    ca = st.selectbox("Major Vessels (ca)", [0, 1, 2, 3, 4])

    predict = st.button("Predict", use_container_width=True)

with right:
    st.subheader("Prediction Result")

    if predict:
        values = {
            "age": age,
            "cp": cp,
            "chol": chol,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "ca": ca
        }

        try:
            input_df = pd.DataFrame(
                [[values[f] for f in features]],
                columns=features
            )

            result = model.predict(input_df)[0]

            if result == 1:
                st.error("Model prediction: Heart disease")
            else:
                st.success("Model prediction: No heart disease detected")

            st.warning(
                "This is an experimental prediction, not a medical "
                "diagnosis. Consult a healthcare professional for advice."
            )

        except Exception as e:
            st.error("Prediction failed. Check the model features.")
            st.code(str(e))

    else:
        st.info("Enter the information and click Predict.")
