# ML Dashboard + Flutter API

This project contains:

- `app.py`: Streamlit dashboard for uploading a CSV, preprocessing data, training a model, viewing metrics, and saving the trained model.
- `api.py`: FastAPI service that loads the saved model and exposes `/predict` for Flutter.

## What the Dashboard Does

1. Uploads a CSV dataset.
2. Lets you select the target column.
3. Applies preprocessing:
   - Optional duplicate removal.
   - Optional missing-value cleaning.
   - Numeric missing values: median or mean imputation.
   - Categorical missing values: mode or `Unknown`.
   - Numeric scaling: `StandardScaler`, `MinMaxScaler`, or no scaling.
   - Feature encoding: categorical feature columns use `OneHotEncoder`.
   - Target encoding: the selected target column uses `LabelEncoder`.
   - Optional class balancing: `SMOTE` on the training split only.
4. Trains one of three models:
   - Random Forest.
   - SVM.
   - Logistic Regression.
5. Shows accuracy, precision, recall, F1 score, classification report, and a confusion matrix.
6. Saves the model and preprocessing pipeline to `models/trained_model.joblib`.

## Run the Streamlit Dashboard

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_dashboard.ps1
```

## Run the API for Flutter

Train a model first from the dashboard, then run:

```bash
.\run_api.ps1
```

Test request:

```json
{
  "features": {
    "age": 30,
    "salary": 50000,
    "gender": "Male"
  }
}
```

Flutter can send a POST request to:

```text
http://YOUR_PC_IP:8000/predict
```

There is also a ready Flutter helper in `flutter_prediction_service.dart`.

The response will be:

```json
{
  "prediction": "class_name"
}
```
