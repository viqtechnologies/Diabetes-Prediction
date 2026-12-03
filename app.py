
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 38px;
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

    .info-text {
        color: #777777;
        font-size: 13px;
        margin-top: -10px;
        margin-bottom: 12px;
    }

    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-top: 20px;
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

# --------------------------------------------------
# MODEL PATHS
# --------------------------------------------------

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

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)

    if FEATURE_PATH.exists():
        features = joblib.load(FEATURE_PATH)
    elif hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)
    else:
        features = EXPECTED_FEATURES

    return model, list(features)


try:
    model, feature_names = load_model()

except Exception as e:
    model = None
    feature_names = None
    st.error(f"Error loading trained model: {e}")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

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
    "This application is designed for educational screening purposes. "
    "It cannot diagnose or rule out diabetes."
)

# --------------------------------------------------
# MODEL AVAILABILITY
# --------------------------------------------------

if model is None:

    st.error(
        "Trained model not found. Please ensure that "
        "models/diabetes_model.joblib is available."
    )

    st.code("python train_model.py")

    st.stop()


# Validate model feature compatibility
if set(feature_names) != set(EXPECTED_FEATURES):

    st.error(
        "The features saved with the model do not match "
        "the expected six diabetes model features."
    )

    st.stop()


# --------------------------------------------------
# PATIENT INFORMATION FORM
# --------------------------------------------------

st.subheader("Enter Patient Information")

with st.form("diabetes_prediction_form"):

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    st.divider()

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
            "Dataset observed range: approximately 21–81 years."
        )

        if gender == "Female":

            pregnancies = st.number_input(
                "Number of Pregnancies",
                min_value=0,
                max_value=30,
                value=0,
                step=1
            )

            st.caption(
                "Enter the total number of previous pregnancies. "
                "Dataset observed range: 0–17."
            )

        else:

            pregnancies = 0

            st.info(
                "Pregnancy information is not applicable. "
                "The model input is set to 0."
            )

        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=0.0,
            max_value=600.0,
            value=110.0,
            step=1.0
        )

        st.caption(
            "Dataset measurement: 2-hour glucose. "
            "General reference: below 140 mg/dL."
        )

    # ----------------------------------------------
    # RIGHT COLUMN
    # ----------------------------------------------

    with col2:

        blood_pressure = st.number_input(
            "Diastolic Blood Pressure (mmHg)",
            min_value=0.0,
            max_value=200.0,
            value=72.0,
            step=1.0
        )

        st.caption(
            "Enter the lower number from a BP reading such as 120/80. "
            "General reference: approximately 60–79 mmHg."
        )

        insulin = st.number_input(
            "Insulin Level (µU/mL)",
            min_value=0.0,
            max_value=1000.0,
            value=80.0,
            step=1.0
        )

        st.caption(
            "Use the value from the patient's laboratory report. "
            "Reference intervals depend on the test and laboratory."
        )

        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=0.0,
            max_value=100.0,
            value=27.0,
            step=0.1
        )

        st.caption(
            "General adult reference reading: 18.5–24.9 kg/m²."
        )

    st.divider()

    family_history = st.selectbox(
        "Family History of Diabetes",
        ["No", "Yes"]
    )

    st.caption(
        "Collected for reference only. Family history is not used "
        "in this model because the training dataset does not contain "
        "a direct family-history feature."
    )

    st.warning(
        "Reference readings are general guidance, not diagnostic "
        "thresholds. Follow the patient's laboratory report and "
        "healthcare professional's advice."
    )

    predict_button = st.form_submit_button(
        "Predict Diabetes Risk",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button:

    if gender == "Male":

        st.error(
            "Prediction is unavailable for male candidates. "
            "The current model was trained using a dataset "
            "containing female participants only. A suitable "
            "dataset and a separately validated model are needed "
            "before assessing male candidates."
        )

    elif (
        age <= 0
        or glucose <= 0
        or blood_pressure <= 0
        or insulin < 0
        or bmi <= 0
    ):

        st.error(
            "Please enter valid positive readings for the "
            "patient's measurements."
        )

    else:

        # Prepare patient input
        patient_data = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "Insulin": insulin,
            "BMI": bmi,
            "Age": age
        }

        input_df = pd.DataFrame(
            [patient_data]
        )

        # Match training feature order
        input_df = input_df[feature_names]

        try:

            prediction = model.predict(input_df)[0]

            # Get probability when supported
            probability = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_df)[0]

                classes = list(model.classes_)

                if 1 in classes:
                    probability = float(
                        probabilities[classes.index(1)]
                    )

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
                "The model output is an estimate based on its "
                "training data. It is not a confirmed diagnosis "
                "or a calibrated individual clinical risk."
            )

            # Display submitted patient readings
            with st.expander("View Entered Patient Information"):

                result_data = {
                    "Parameter": [
                        "Gender",
                        "Age",
                        "Pregnancies",
                        "Glucose",
                        "Diastolic Blood Pressure",
                        "Insulin",
                        "BMI",
                        "Family History"
                    ],

                    "Value": [
                        gender,
                        f"{age} years",
                        pregnancies,
                        f"{glucose} mg/dL",
                        f"{blood_pressure} mmHg",
                        f"{insulin} µU/mL",
                        f"{bmi} kg/m²",
                        family_history
                    ]
                }

                st.table(
                    pd.DataFrame(result_data)
                )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Diabetes Risk Assessment | Machine Learning Based "
    "Educational Screening Application"
)

st.caption(
    "This application is not a substitute for laboratory "
    "testing, medical evaluation, or professional diagnosis."
)
