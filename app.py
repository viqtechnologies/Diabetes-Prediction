
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "diabetes_model.joblib"

FEATURES_PATH = BASE_DIR / "models" / "feature_names.joblib"


st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="centered"
)


# --------------------------------------------------
# 2. Application heading
# --------------------------------------------------

st.title("🩺 Diabetes Risk Assessment")

st.caption(
    "AI-powered diabetes risk prediction using machine learning"
)

st.info(
    "This application is designed for educational screening "
    "purposes. It cannot diagnose or rule out diabetes."
)


# --------------------------------------------------
# 3. Load trained model
# --------------------------------------------------

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():

    st.error(
        "Trained model not found. Please train the model first."
    )

    st.code(
        "python train_model.py",
        language="bash"
    )

    st.stop()


@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    feature_names = joblib.load(FEATURES_PATH)

    return model, feature_names


model, feature_names = load_model()


# --------------------------------------------------
# 4. Patient input form
# --------------------------------------------------

st.subheader("Enter Patient Information")

with st.form("diabetes_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=120,
            value=35
        )

        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0,
            max_value=20,
            value=0
        )

        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=0.0,
            max_value=500.0,
            value=110.0
        )

    with col2:

        blood_pressure = st.number_input(
            "Blood Pressure (mmHg)",
            min_value=0.0,
            max_value=250.0,
            value=72.0
        )

        insulin = st.number_input(
            "Insulin Level (mu U/mL)",
            min_value=0.0,
            max_value=2000.0,
            value=80.0
        )

        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=0.0,
            max_value=100.0,
            value=27.0
        )

    # Family history input.
    family_history = st.selectbox(
        "Family History of Diabetes",
        ["No", "Yes"]
    )

    st.caption(
        "Family history is collected for reference, but is not "
        "used in this model's calculation because the current "
        "dataset does not contain a direct family history feature."
    )

    submitted = st.form_submit_button(
        "Predict Diabetes Risk",
        type="primary",
        use_container_width=True
    )


# --------------------------------------------------
# 5. Generate prediction
# --------------------------------------------------

if submitted:

    patient_data = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "Insulin": insulin,
        "BMI": bmi,
        "Age": age
    }

    # Convert inputs into a DataFrame.
    input_data = pd.DataFrame(
        [patient_data]
    )

    # Ensure the features match the model's expected order.
    input_data = input_data.reindex(
        columns=feature_names
    )

    # Generate model probability.
    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    # --------------------------------------------------
    # 6. Display prediction results
    # --------------------------------------------------

    st.divider()

    st.subheader("Prediction Results")

    st.metric(
        "Estimated Model Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(probability)

    st.caption(
        "This is a model-generated probability, not a clinically "
        "validated personal risk estimate."
    )

    if probability >= 0.5:

        st.warning(
            "The model flagged this entry as higher risk. "
            "Consider discussing appropriate diabetes screening "
            "tests with a healthcare professional."
        )

    else:

        st.info(
            "The model did not flag this entry above its default "
            "threshold. This does not rule out diabetes."
        )

    # --------------------------------------------------
    # 7. Family history information
    # --------------------------------------------------

    st.markdown("### Family History")

    if family_history == "Yes":

        st.write(
            "A family history of diabetes was reported. "
            "Family history can be relevant to diabetes risk, "
            "but it was not included in this model's calculation."
        )

    else:

        st.write(
            "No family history of diabetes was reported. "
            "This information was not included in the model's calculation."
        )

    # --------------------------------------------------
    # 8. Patient information summary
    # --------------------------------------------------

    st.markdown("### Patient Information")

    st.dataframe(
        pd.DataFrame(
            [patient_data]
        ).T.rename(
            columns={0: "Entered Value"}
        ),
        use_container_width=True
    )

    # --------------------------------------------------
    # 9. General health guidance
    # --------------------------------------------------

    st.markdown("### General Health Guidance")

    st.write(
        "If you are concerned about diabetes, consult a qualified "
        "healthcare professional. They may recommend laboratory "
        "testing such as fasting plasma glucose, HbA1c, or an oral "
        "glucose tolerance test."
    )

    st.warning(
        "Do not use this prediction to make medication or treatment "
        "decisions. A low model estimate does not mean that a person "
        "is free from diabetes."
    )


# --------------------------------------------------
# 10. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Educational demonstration only. Patient entries are not saved."
)
