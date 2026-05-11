import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC


MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "trained_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

PALETTES = {
    "Ocean": {"primary": "#2563eb", "accent": "#14b8a6", "cmap": "mako"},
    "Emerald": {"primary": "#059669", "accent": "#84cc16", "cmap": "crest"},
    "Rose": {"primary": "#e11d48", "accent": "#f97316", "cmap": "rocket"},
    "Slate": {"primary": "#475569", "accent": "#38bdf8", "cmap": "viridis"},
}


st.set_page_config(page_title="ML Dashboard", page_icon="ML", layout="wide")


def inject_styles(palette):
    st.markdown(
        f"""
        <style>
            .block-container {{
                padding-top: 1.5rem;
                max-width: 1240px;
            }}
            [data-testid="stMetricValue"] {{
                font-size: 1.85rem;
            }}
            .hero {{
                padding: 1.35rem 1.5rem;
                border: 1px solid rgba(255,255,255,.10);
                border-radius: 8px;
                background:
                    linear-gradient(135deg, {palette["primary"]}33, {palette["accent"]}26),
                    linear-gradient(180deg, rgba(255,255,255,.05), rgba(255,255,255,.01));
                margin-bottom: 1rem;
            }}
            .hero h1 {{
                margin: 0 0 .25rem 0;
                font-size: 2rem;
                letter-spacing: 0;
            }}
            .muted {{
                color: rgba(250,250,250,.72);
                margin: 0;
            }}
            .section-note {{
                color: rgba(250,250,250,.72);
                font-size: .92rem;
            }}
            div[data-testid="stAlert"] {{
                border-radius: 8px;
            }}
            .workflow {{
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: .65rem;
                margin: .75rem 0 1rem 0;
            }}
            .workflow div {{
                border: 1px solid rgba(255,255,255,.10);
                border-radius: 8px;
                padding: .75rem .85rem;
                background: rgba(255,255,255,.035);
                font-size: .92rem;
            }}
            .workflow strong {{
                display: block;
                color: {palette["accent"]};
                margin-bottom: .15rem;
            }}
            @media (max-width: 800px) {{
                .workflow {{
                    grid-template-columns: 1fr;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_file(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)


def clean_dataframe(df, drop_duplicates=True, missing_enabled=True, numeric_strategy="Median", categorical_strategy="Mode"):
    cleaned = df.copy()
    log = []

    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        removed = before - len(cleaned)
        log.append(("Duplicate rows", f"Removed {removed:,} rows"))

    if missing_enabled:
        for col in cleaned.columns:
            missing = int(cleaned[col].isna().sum())
            if missing == 0:
                continue

            if pd.api.types.is_numeric_dtype(cleaned[col]):
                if missing == len(cleaned):
                    value = 0
                elif numeric_strategy == "Mean":
                    value = cleaned[col].mean()
                else:
                    value = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(value)
                log.append((col, f"Filled {missing:,} numeric missing values with {numeric_strategy.lower()}"))
            else:
                if missing == len(cleaned):
                    value = "Unknown"
                else:
                    value = cleaned[col].mode(dropna=True)[0]
                cleaned[col] = cleaned[col].fillna(value)
                log.append((col, f"Filled {missing:,} categorical missing values with {categorical_strategy.lower()}"))

    return cleaned, log


def split_feature_types(X):
    numeric_cols = []
    categorical_cols = []

    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols


def get_scaler(name):
    if name == "StandardScaler":
        return StandardScaler()
    if name == "MinMaxScaler":
        return MinMaxScaler()
    return "passthrough"


def build_preprocessor(X, numeric_strategy, categorical_strategy, scaler_name):
    numeric_cols, categorical_cols = split_feature_types(X)

    numeric_imputer_strategy = "mean" if numeric_strategy == "Mean" else "median"
    categorical_imputer_strategy = "most_frequent" if categorical_strategy == "Mode" else "constant"
    categorical_fill_value = None if categorical_strategy == "Mode" else "Unknown"

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=numeric_imputer_strategy)),
            ("scaler", get_scaler(scaler_name)),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=categorical_imputer_strategy, fill_value=categorical_fill_value)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    return preprocessor, numeric_cols, categorical_cols


def make_preprocessed_preview(data, target_column, numeric_strategy, categorical_strategy, scaler_name, rows=30):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y.astype(str))

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(
        X,
        numeric_strategy=numeric_strategy,
        categorical_strategy=categorical_strategy,
        scaler_name=scaler_name,
    )
    transformed = preprocessor.fit_transform(X)
    feature_names = preprocessor.get_feature_names_out()

    preview = pd.DataFrame(transformed[:rows], columns=feature_names)
    preview[f"{target_column}_label_encoded"] = y_encoded[:rows]

    label_map = pd.DataFrame(
        {
            "original_class": label_encoder.classes_,
            "encoded_label": range(len(label_encoder.classes_)),
        }
    )

    return preview, label_map, numeric_cols, categorical_cols, feature_names


def friendly_feature_names(feature_names):
    readable = []
    for name in feature_names:
        if name.startswith("numeric__"):
            readable.append((name, "Scaled numeric feature"))
        elif name.startswith("categorical__"):
            readable.append((name, "One Hot encoded feature"))
        else:
            readable.append((name, "Preprocessed feature"))
    return pd.DataFrame(readable, columns=["generated_column", "type"])


def default_target_index(columns):
    cols = list(columns)
    for preferred in ["purchased", "target", "label", "class"]:
        if preferred in cols:
            return cols.index(preferred)
    return len(cols) - 1 if cols else 0


def get_model(model_name, params):
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"] if params["max_depth"] > 0 else None,
            class_weight="balanced" if params["class_weight"] else None,
            random_state=42,
        )
    if model_name == "SVM":
        return SVC(C=params["C"], kernel=params["kernel"], probability=True, random_state=42)
    return LogisticRegression(C=params["C"], max_iter=1000, random_state=42)


def save_artifacts(model, preprocessor, label_encoder, metadata):
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "preprocessor": preprocessor, "label_encoder": label_encoder}, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def plot_confusion_matrix(y_true, y_pred, labels, cmap):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        linewidths=1,
        linecolor="#1f2937",
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 12, "color": "white"},
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    return fig


def plot_missing_values(df, palette):
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=missing.values, y=missing.index, color=palette["accent"], ax=ax)
    ax.set_xlabel("Missing values")
    ax.set_ylabel("Column")
    ax.set_title("Missing Values by Column")
    fig.tight_layout()
    return fig


def plot_target_distribution(y, palette):
    counts = y.astype(str).value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=counts.index, y=counts.values, color=palette["primary"], ax=ax)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title("Target Distribution")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


with st.sidebar:
    st.header("Dashboard")
    palette_name = st.selectbox("Color theme", list(PALETTES.keys()))
    palette = PALETTES[palette_name]
    st.divider()

    st.header("Dataset")
    file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])

    st.divider()
    st.header("Cleaning")
    apply_cleaning = st.toggle("Clean data before training", value=True)
    drop_duplicates = st.checkbox("Drop duplicate rows", value=True, disabled=not apply_cleaning)
    missing_enabled = st.checkbox("Fill missing values", value=True, disabled=not apply_cleaning)
    numeric_strategy = st.selectbox("Numeric missing strategy", ["Median", "Mean"], disabled=not apply_cleaning or not missing_enabled)
    categorical_strategy = st.selectbox("Categorical missing strategy", ["Mode", "Unknown"], disabled=not apply_cleaning or not missing_enabled)

    st.divider()
    st.header("Preprocessing")
    scaler_name = st.selectbox("Numeric scaling", ["StandardScaler", "MinMaxScaler", "None"])
    use_smote = st.toggle("Use SMOTE on training data", value=False)
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)

inject_styles(palette)

st.markdown(
    """
    <div class="hero">
        <h1>ML Training Dashboard</h1>
        <p class="muted">Simple flow: upload data, review cleaning, review preprocessing output, train, then predict.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not file:
    st.info("Upload a CSV or Excel file to start.")
    st.stop()

try:
    raw_data = load_file(file)
except Exception as exc:
    st.error(f"Could not read file: {exc}")
    st.stop()

if raw_data.empty:
    st.error("The uploaded file is empty.")
    st.stop()

cleaned_data, cleaning_log = clean_dataframe(
    raw_data,
    drop_duplicates=drop_duplicates,
    missing_enabled=missing_enabled,
    numeric_strategy=numeric_strategy,
    categorical_strategy=categorical_strategy,
) if apply_cleaning else (raw_data.copy(), [])

active_data = cleaned_data if apply_cleaning else raw_data

selected_target = st.selectbox(
    "Target column",
    active_data.columns,
    index=default_target_index(active_data.columns),
    help="This is the column the model will learn to predict.",
)

st.markdown(
    """
    <div class="workflow">
        <div><strong>1. Profile</strong>Check shape, missing values, and column types.</div>
        <div><strong>2. Clean</strong>Use the cleaned dataframe for the next steps.</div>
        <div><strong>3. Preprocess</strong>Scale numeric columns and One Hot encode categorical columns.</div>
        <div><strong>4. Train</strong>Train the selected model on the processed data.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

profile_tab, prep_tab, train_tab, predict_tab = st.tabs(
    ["1 Data", "2 Clean + Preprocess", "3 Train", "4 Predict"]
)

with profile_tab:
    st.subheader("Dataset Overview")
    rows, cols = raw_data.shape
    missing_total = int(raw_data.isna().sum().sum())
    duplicate_total = int(raw_data.duplicated().sum())
    numeric_total = len(raw_data.select_dtypes(include=np.number).columns)
    categorical_total = cols - numeric_total

    metric_cols = st.columns(5)
    metric_cols[0].metric("Rows", f"{rows:,}")
    metric_cols[1].metric("Columns", f"{cols:,}")
    metric_cols[2].metric("Missing values", f"{missing_total:,}")
    metric_cols[3].metric("Duplicate rows", f"{duplicate_total:,}")
    metric_cols[4].metric("Categorical cols", f"{categorical_total:,}")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Preview")
        st.dataframe(raw_data.head(30), use_container_width=True)
    with right:
        st.subheader("Missing Values")
        missing_table = raw_data.isna().sum().rename("missing_values").reset_index().rename(columns={"index": "column"})
        missing_table["missing_percent"] = (missing_table["missing_values"] / len(raw_data) * 100).round(2)
        st.dataframe(missing_table, use_container_width=True, hide_index=True)

    missing_fig = plot_missing_values(raw_data, palette)
    if missing_fig:
        st.pyplot(missing_fig, use_container_width=True)
    else:
        st.success("No missing values found in the raw dataset.")

with prep_tab:
    st.subheader("Before Training: Cleaned Data")
    if apply_cleaning:
        st.caption("Cleaning is enabled. This version will be used for training.")
        clean_metrics = st.columns(4)
        clean_metrics[0].metric("Rows before", f"{len(raw_data):,}")
        clean_metrics[1].metric("Rows after", f"{len(cleaned_data):,}")
        clean_metrics[2].metric("Missing before", f"{int(raw_data.isna().sum().sum()):,}")
        clean_metrics[3].metric("Missing after", f"{int(cleaned_data.isna().sum().sum()):,}")

        if cleaning_log:
            st.dataframe(pd.DataFrame(cleaning_log, columns=["Step", "Action"]), use_container_width=True, hide_index=True)
        else:
            st.info("Cleaning was enabled, but no duplicate or missing-value changes were needed.")

        st.download_button(
            "Download cleaned CSV",
            cleaned_data.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.warning("Cleaning is disabled. Training will use the raw uploaded data.")

    st.dataframe(active_data.head(50), use_container_width=True)
    st.caption("This table is the dataframe after cleaning. The next table shows the numeric model-ready version after preprocessing.")

    st.subheader("Before Training: Preprocessing Output")
    target_for_preview = selected_target
    preview_X = active_data.drop(columns=[target_for_preview])
    preview_numeric, preview_categorical = split_feature_types(preview_X)

    plan_cols = st.columns(4)
    plan_cols[0].success(f"Numeric columns: {len(preview_numeric)}")
    plan_cols[1].success(f"Categorical columns: {len(preview_categorical)}")
    plan_cols[2].success(f"Scaler: {scaler_name}")
    plan_cols[3].success("SMOTE: On" if use_smote else "SMOTE: Off")

    st.dataframe(
        pd.DataFrame(
            {
                "numeric_features": pd.Series(preview_numeric),
                "categorical_features": pd.Series(preview_categorical),
            }
        ),
        use_container_width=True,
    )
    st.info("Training uses the cleaned dataframe, then applies numeric scaling + One Hot Encoding before fitting the model.")

    try:
        preview_df, label_map, _, _, feature_names = make_preprocessed_preview(
            active_data,
            target_for_preview,
            numeric_strategy=numeric_strategy,
            categorical_strategy=categorical_strategy,
            scaler_name=scaler_name,
            rows=len(active_data),
        )
    except Exception as exc:
        st.error(f"Could not build preprocessing preview: {exc}")
    else:
        original_feature_count = len(active_data.columns) - 1
        encoded_feature_count = len(feature_names)
        summary_cols = st.columns(3)
        summary_cols[0].metric("Original feature columns", original_feature_count)
        summary_cols[1].metric("Model input columns", encoded_feature_count)
        summary_cols[2].metric("One Hot generated", encoded_feature_count - len(preview_numeric))

        generated_col, label_col = st.columns([1.25, 1])
        with generated_col:
            st.subheader("Generated Model Columns")
            st.dataframe(friendly_feature_names(feature_names), use_container_width=True, hide_index=True)
        with label_col:
            st.subheader("Target Label Encoding")
            st.dataframe(label_map, use_container_width=True, hide_index=True)

        st.subheader("Model-Ready Data")
        st.caption("This is what the model receives: scaled numeric columns, One Hot encoded categorical columns, and label-encoded target.")
        st.dataframe(preview_df.head(50), use_container_width=True)
        st.download_button(
            "Download full preprocessed CSV",
            preview_df.to_csv(index=False).encode("utf-8"),
            file_name="full_preprocessed_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )

with train_tab:
    st.subheader("Train Model")
    target = selected_target
    st.caption(f"Training target: {target}")

    X = active_data.drop(columns=[target])
    y = active_data[target]

    if y.isna().any():
        st.error("The target column still has missing values. Enable cleaning or choose another target.")
        st.stop()

    if y.nunique() < 2:
        st.error("The target column must contain at least two classes.")
        st.stop()

    label_encoder = LabelEncoder()
    y_encoded = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index, name=target)

    train_left, train_right = st.columns([1, 1.15])

    with train_left:
        model_name = st.selectbox("Choose model", ["Random Forest", "SVM", "Logistic Regression"])
        params = {}
        if model_name == "Random Forest":
            params["n_estimators"] = st.slider("n_estimators", 10, 400, 150, 10)
            params["max_depth"] = st.slider("max_depth (0 = None)", 0, 50, 10)
            params["class_weight"] = st.checkbox("Use balanced class weight", value=True)
        elif model_name == "SVM":
            params["C"] = st.slider("C", 0.1, 10.0, 1.0, 0.1)
            params["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
        else:
            params["C"] = st.slider("C", 0.1, 10.0, 1.0, 0.1)

    with train_right:
        st.pyplot(plot_target_distribution(y, palette), use_container_width=True)
        with st.expander("Label Encoding for target"):
            label_map = pd.DataFrame(
                {
                    "original_class": label_encoder.classes_,
                    "encoded_label": range(len(label_encoder.classes_)),
                }
            )
            st.dataframe(label_map, use_container_width=True, hide_index=True)

    if st.button("Train Model", type="primary", use_container_width=True):
        preprocessor, numeric_cols, categorical_cols = build_preprocessor(
            X,
            numeric_strategy=numeric_strategy,
            categorical_strategy=categorical_strategy,
            scaler_name=scaler_name,
        )

        try:
            stratify = y_encoded if y_encoded.value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y_encoded,
                test_size=test_size,
                random_state=42,
                stratify=stratify,
            )
        except ValueError as exc:
            st.error(f"Train/test split failed: {exc}")
            st.stop()

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        y_train_processed = y_train.copy()

        feature_names = preprocessor.get_feature_names_out()
        preprocessed_preview = pd.DataFrame(
            X_train_processed[:30],
            columns=feature_names,
        )
        preprocessed_preview[target] = y_train.iloc[:30].values

        smote_status = "Not used"
        if use_smote:
            try:
                min_class_count = y_train.value_counts().min()
                k_neighbors = max(1, min(5, int(min_class_count) - 1))
                smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                X_train_processed, y_train_processed = smote.fit_resample(X_train_processed, y_train_processed)
                smote_status = f"Applied with k_neighbors={k_neighbors}"
            except ValueError as exc:
                st.error(f"SMOTE could not run on this dataset: {exc}")
                st.stop()

        model = get_model(model_name, params)
        model.fit(X_train_processed, y_train_processed)
        y_pred = model.predict(X_test_processed)

        y_test_display = label_encoder.inverse_transform(y_test)
        y_pred_display = label_encoder.inverse_transform(y_pred)

        labels = label_encoder.classes_.tolist()
        metadata = {
            "target": target,
            "columns": X.columns.tolist(),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "model_name": model_name,
            "params": params,
            "classes": [str(label) for label in labels],
            "cleaning_enabled": apply_cleaning,
            "scaler": scaler_name,
            "smote": smote_status,
            "target_encoding": {str(class_name): int(i) for i, class_name in enumerate(label_encoder.classes_)},
            "generated_feature_count": int(len(feature_names)),
        }

        st.session_state.model = model
        st.session_state.preprocessor = preprocessor
        st.session_state.label_encoder = label_encoder
        st.session_state.metadata = metadata
        st.session_state.training_data = active_data.copy()
        save_artifacts(model, preprocessor, label_encoder, metadata)

        st.subheader("Training Results")
        pipeline_cols = st.columns(4)
        pipeline_cols[0].metric("Cleaned rows used", f"{len(active_data):,}")
        pipeline_cols[1].metric("Original features", f"{len(X.columns):,}")
        pipeline_cols[2].metric("Model input columns", f"{len(feature_names):,}")
        pipeline_cols[3].metric("Categorical encoded", f"{len(categorical_cols):,}")

        result_cols = st.columns(4)
        result_cols[0].metric("Accuracy", f"{accuracy_score(y_test_display, y_pred_display):.3f}")
        result_cols[1].metric("Precision", f"{precision_score(y_test_display, y_pred_display, average='macro', zero_division=0):.3f}")
        result_cols[2].metric("Recall", f"{recall_score(y_test_display, y_pred_display, average='macro', zero_division=0):.3f}")
        result_cols[3].metric("F1 score", f"{f1_score(y_test_display, y_pred_display, average='macro', zero_division=0):.3f}")

        detail_cols = st.columns([1, 1])
        with detail_cols[0]:
            st.pyplot(plot_confusion_matrix(y_test_display, y_pred_display, labels, PALETTES[palette_name]["cmap"]), use_container_width=True)
        with detail_cols[1]:
            report = classification_report(y_test_display, y_pred_display, zero_division=0, output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

        with st.expander("Preprocessed training data preview"):
            st.caption("This is the actual numeric matrix after cleaning, scaling, One Hot Encoding, and target Label Encoding.")
            st.dataframe(preprocessed_preview, use_container_width=True)
            st.download_button(
                "Download preprocessed training preview",
                preprocessed_preview.to_csv(index=False).encode("utf-8"),
                file_name="preprocessed_training_preview.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.success(f"Model saved to {MODEL_PATH}. The FastAPI service can now serve predictions to Flutter.")

with predict_tab:
    st.subheader("Live Prediction")
    if "model" not in st.session_state:
        st.info("Train a model first, then prediction inputs will appear here.")
    else:
        metadata = st.session_state.metadata
        source_data = st.session_state.training_data
        prediction_values = {}
        input_cols = st.columns(2)

        for index, col in enumerate(metadata["columns"]):
            with input_cols[index % 2]:
                if col in metadata["numeric_columns"]:
                    default_value = float(pd.to_numeric(source_data[col], errors="coerce").median())
                    if np.isnan(default_value):
                        default_value = 0.0
                    prediction_values[col] = st.number_input(col, value=default_value)
                else:
                    options = sorted(source_data[col].dropna().astype(str).unique().tolist())
                    if options:
                        prediction_values[col] = st.selectbox(col, options)
                    else:
                        prediction_values[col] = st.text_input(col)

        if st.button("Predict", type="primary", use_container_width=True):
            input_df = pd.DataFrame([prediction_values])
            processed = st.session_state.preprocessor.transform(input_df)
            pred_encoded = st.session_state.model.predict(processed)[0]
            pred = st.session_state.label_encoder.inverse_transform([pred_encoded])[0]
            st.success(f"Prediction: {pred}")

        with st.expander("Flutter request example"):
            st.code(
                json.dumps({"features": prediction_values}, indent=2),
                language="json",
            )
