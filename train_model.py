
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report
)


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

DATA_PATH = BASE_DIR / "data" / "diabetes.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# These are the six features used by the model.
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "Insulin",
    "BMI",
    "Age"
]

TARGET = "Outcome"

# These measurements cannot realistically be zero.
# Zero values will be treated as missing.
ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "Insulin",
    "BMI"
]

# The original Pima dataset has nine columns.
# It does not contain a direct family history Yes/No field.
ALL_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]


# --------------------------------------------------
# 2. Load and prepare the dataset
# --------------------------------------------------

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place diabetes.csv inside the data folder."
        )

    # Your CSV has no header row.
    # Assign the correct column names manually.
    df = pd.read_csv(
        DATA_PATH,
        header=None,
        names=ALL_COLUMNS
    )

    # Convert expected columns to numeric values.
    for column in ALL_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove rows without a valid target.
    df = df.dropna(subset=[TARGET])

    # Keep only the six selected features and target.
    df = df[FEATURES + [TARGET]].copy()

    # Remove invalid target values.
    df = df[df[TARGET].isin([0, 1])]

    # Replace impossible zero measurements with missing values.
    for column in ZERO_AS_MISSING:
        df.loc[df[column] == 0, column] = float("nan")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    if y.nunique() != 2:
        raise ValueError(
            "The dataset must contain both Outcome classes: 0 and 1."
        )

    return X, y


# --------------------------------------------------
# 3. Train and evaluate models
# --------------------------------------------------

def main():

    print("Loading diabetes dataset...")

    X, y = load_dataset()

    print(f"Dataset shape: {X.shape}")
    print(f"Features used: {FEATURES}")
    print(f"Total records: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Define machine learning models.
    models = {
        "Logistic Regression": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced"
                )
            )
        ]),

        "Random Forest": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                    min_samples_leaf=3
                )
            )
        ])
    }

    best_model = None
    best_model_name = None
    best_auc = -1

    results = []

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        auc = roc_auc_score(
            y_test,
            probabilities
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC-AUC: {auc:.4f}")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        results.append({
            "model": model_name,
            "accuracy": round(accuracy, 4),
            "roc_auc": round(auc, 4)
        })

        # Select the model with the highest ROC-AUC.
        if auc > best_auc:

            best_auc = auc
            best_model = model
            best_model_name = model_name

    # --------------------------------------------------
    # 4. Save trained model and metadata
    # --------------------------------------------------

    model_path = MODEL_DIR / "diabetes_model.joblib"

    features_path = MODEL_DIR / "feature_names.joblib"

    metrics_path = MODEL_DIR / "training_metrics.json"

    joblib.dump(
        best_model,
        model_path
    )

    joblib.dump(
        FEATURES,
        features_path
    )

    metrics = {
        "selected_model": best_model_name,
        "test_roc_auc": round(best_auc, 4),
        "features": FEATURES,
        "comparison": results,
        "dataset_records": len(X),
        "note": (
            "Educational model trained on a small, "
            "population-specific dataset. "
            "Not clinically validated."
        )
    }

    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    print("\nTraining completed successfully!")

    print(f"Selected model: {best_model_name}")
    print(f"Best ROC-AUC: {best_auc:.4f}")

    print(f"Model saved at: {model_path}")
    print(f"Features saved at: {features_path}")
    print(f"Metrics saved at: {metrics_path}")


if __name__ == "__main__":
    main()
