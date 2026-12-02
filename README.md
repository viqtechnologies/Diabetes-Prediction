# AI Diabetes Risk Estimator

A Streamlit + scikit-learn educational prototype that estimates diabetes probability from eight measurements in the Pima Indians Diabetes dataset.

## Important limitation

This is **not a medical device, diagnostic system, or clinically validated risk calculator**. It is intended for learning and demonstration only. The Pima dataset is small and represents a limited population (adult women of Pima Indian heritage); results may not generalize to other populations. Do not use it to make treatment, screening, or emergency decisions. A clinician and appropriate laboratory tests are required for diagnosis.

## Features

- Streamlit interface for entering measurements
- Random Forest classifier with a preprocessing pipeline
- Handles zero values in selected fields as missing and imputes medians
- Stratified train/test split
- Evaluation report: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
- Downloadable JSON estimate
- Model artifact saved locally

## Requirements

- Python 3.10–3.12 recommended
- Internet access for the first training run, unless you provide the dataset yourself

## Setup (Windows PowerShell)

```powershell
cd diabetes_risk_ai_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

The training script downloads the public CSV into `data/diabetes.csv` if it is not present. If downloading fails, download the Pima Indians Diabetes CSV and place it at that path. The CSV can be headerless (9 columns) or contain the expected column names.

## Project structure

```text
diabetes_risk_ai_project/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
├── models/
└── reports/
```

## Outputs

- `models/diabetes_risk_model.joblib` — trained pipeline and metadata
- `reports/evaluation.json` — held-out test metrics

## Dataset

Pima Indians Diabetes dataset. The project downloads a public CSV mirror on first training run. Cite the original dataset and review its limitations before any reuse or publication. This is not a representative dataset for all patients.

## Deployment

For Streamlit Community Cloud, push the project to a GitHub repository, ensure `requirements.txt` is present, and include the trained model artifact only if your deployment policy allows it. The app will show a message if the model file is absent. Do not commit identifiable patient information or real medical records.
