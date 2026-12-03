
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}

.sub-title {
    text-align: center;
    color: #888888;
    font-size: 16px;
    margin-bottom: 25px;
}

div.stButton > button {
    width: 100%;
    background-color: #C93446;
    color: white;
    border-radius: 8px;
    height: 48px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #A92335;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# MODEL PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "diabetes_model.joblib"
FEATURE_PATH = MODEL_DIR / "feature_names.joblib"

EXPECTED_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "Insulin",
    "BMI",
    "Age"
]

# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, None

    loaded_model = joblib.load(MODEL_PATH)

    if FEATURE_PATH.exists():
        loaded_features = joblib.load(FEATURE_PATH)

    elif hasattr(loaded_model, "feature_names_in_"):
        loaded_features = list(loaded_model.feature_names_in_)

    else:
        loaded_features = EXPECTED_FEATURES

    return loaded_model, list(loaded_features)


try:
    model, feature_names = load_model()

except Exception as e:
    model = None
    feature_names = None
    st.error(f"Model loading error: {e}")

# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🩺 Diabetes Risk Assessment</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'AI-powered diabetes risk prediction using machine learning'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "This application is designed for educational screening "
    "purposes. It cannot diagnose or rule out diabetes."
)

# ==================================================
# MODEL CHECK
# ==================================================

if model is None:

    st.error(
        "Trained model not found. Please check the models folder."
    )

    st.code("python train_model.py")
    st.stop()


if set(feature_names) != set(EXPECTED_FEATURES):

    st.error(
        "The saved model features do not match the expected "
        "diabetes model features. Please check your training file."
    )

    st.stop()

# ==================================================
# GENDER SELECTION
# Keep outside the form so the form updates immediately.
# ==================================================

st.subheader("Enter Patient Information")

gender = st.selectbox(
    "Select Gender",
    ["Female", "Male"],
    key="patient_gender"
)

st.divider()

# ==================================================
# PATIENT INPUT FORM
# ==================================================

with st.form("diabetes_prediction_form"):

    col1, col2 = st.columns(2)

    # ----------------------------------------------
    # LEFT COLUMN
    # ----------------------------------------------

    with col1:

        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=35,
            step=1
        )

        st.caption(
            "Accepted input range: 1–120 years"
        )

        # Pregnancy field appears only for females

        if gender == "Female":

            pregnancies = st.number_input(
                "Number of Pregnancies",
                min_value=0,
                max_value=30,
                value=0,
                step=1
            )

            st.caption(
                "Accepted input range: 0–30 pregnancies"
            )

        else:

            # No pregnancy input is displayed for males
            pregnancies = 0

        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=1.0,
            max_value=600.0,
            value=110.0,
            step=1.0
        )

        st.caption(
            "Accepted input range: 1–600 mg/dL"
        )

    # ----------------------------------------------
    # RIGHT COLUMN
    # ----------------------------------------------

    with col2:

        blood_pressure = st.number_input(
            "Diastolic Blood Pressure (mmHg)",
            min_value=1.0,
            max_value=200.0,
            value=72.0,
            step=1.0
        )

        st.caption(
            "Accepted input range: 1–200 mmHg. "
            "Enter the lower reading from a BP measurement "
            "such as 120/80."
        )

        insulin = st.number_input(
            "Insulin Level (µU/mL)",
            min_value=0.0,
            max_value=1000.0,
            value=80.0,
            step=1.0
        )

        st.caption(
            "Accepted input range: 0–1000 µU/mL"
        )

        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=1.0,
            max_value=100.0,
            value=27.0,
            step=0.1
        )

        st.caption(
            "Accepted input range: 1–100 kg/m²"
        )

    st.divider()

    family_history = st.selectbox(
        "Family History of Diabetes",
        ["No", "Yes"]
    )

    st.caption(
        "Collected for reference only. Family history is not "
        "used in the current model prediction."
    )

    st.warning(
        "The displayed minimum and maximum values are input "
        "limits for this application. They are not clinical "
        "normal ranges. Use actual patient measurements."
    )

    predict_button = st.form_submit_button(
        "Predict Diabetes Risk",
        use_container_width=True
    )

# ==================================================
# PREDICTION
# ==================================================

if predict_button:

    # The Pima training dataset contains female participants only.
    # Therefore, male predictions are not supported by this model.

    if gender == "Male":

        st.error(
            "Prediction is currently unavailable for male patients. "
            "The existing model was trained using a dataset "
            "containing female participants only. A suitable "
            "dataset and a separately validated model are required "
            "before making predictions for male patients."
        )

    else:

        try:

            patient_data = {
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "Insulin": insulin,
                "BMI": bmi,
                "Age": age
            }

            input_df = pd.DataFrame([patient_data])

            # Match the exact feature order used during training
            input_df = input_df[feature_names]

            # Model prediction
            prediction = model.predict(input_df)[0]

            probability = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_df)[0]
                classes = list(model.classes_)

                if 1 in classes:

                    probability = float(
                        probabilities[classes.index(1)]
                    )

            # --------------------------------------
            # DISPLAY RESULTS
            # --------------------------------------

            st.divider()
            st.subheader("Prediction Result")

            if int(prediction) == 1:

                st.error(
                    "The model indicates an increased diabetes risk."
                )

            else:

                st.success(
                    "The model did not identify an increased "
                    "diabetes risk based on the entered values."
                )

            if probability is not None:

                st.metric(
                    "Model Estimated Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(
                    max(0.0, min(1.0, probability))
                )

            st.caption(
                "This probability is a model output, not a "
                "clinically validated individual risk percentage."
            )

            # --------------------------------------
            # PATIENT INFORMATION SUMMARY
            # --------------------------------------

            with st.expander("View Patient Information"):

                result_data = {
                    "Parameter": [
                        "Gender",
                        "Age",
                        "Number of Pregnancies",
                        "Glucose",
                        "Diastolic Blood Pressure",
                        "Insulin",
                        "BMI",
                        "Family History"
                    ],

                    "Reading": [
                        gender,
                        f"{age} years",
                        f"{pregnancies} pregnancies",
                        f"{glucose} mg/dL",
                        f"{blood_pressure} mmHg",
                        f"{insulin} µU/mL",
                        f"{bmi} kg/m²",
                        family_history
                    ]
                }

                st.table(pd.DataFrame(result_data))

        except Exception as e:

            st.error(f"Prediction error: {e}")

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Diabetes Risk Assessment | Machine Learning Based "
    "Educational Screening Application"
)

st.caption(
    "This application is not a substitute for medical "
    "consultation, laboratory testing, or professional diagnosis."
)
