
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EMG Hand Gesture Recognition",
    page_icon="⚡",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
[data-testid="stSidebar"] {
    background-color: #10243a;
}
[data-testid="stSidebar"] * {
    color: white;
}
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #123456;
}
.subtitle {
    font-size: 16px;
    color: #60758b;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e0e8f0;
    text-align: center;
}
.metric-value {
    font-size: 27px;
    font-weight: bold;
    color: #087eaa;
}
.metric-label {
    color: #60758b;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# DIRECTORIES
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("dataset", exist_ok=True)

REG_MODEL_PATH = "models/regression_model.pkl"
CLS_MODEL_PATH = "models/classification_model.pkl"

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "data" not in st.session_state:
    st.session_state.data = None

if "features" not in st.session_state:
    st.session_state.features = None

if "reg_model" not in st.session_state:
    st.session_state.reg_model = None

if "cls_model" not in st.session_state:
    st.session_state.cls_model = None

if "reg_metrics" not in st.session_state:
    st.session_state.reg_metrics = None

if "cls_metrics" not in st.session_state:
    st.session_state.cls_metrics = None

if "predictions" not in st.session_state:
    st.session_state.predictions = None

# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def create_features(data, columns, window=25):

    result = pd.DataFrame(index=data.index)

    for col in columns:
        signal = pd.to_numeric(data[col], errors="coerce")

        result[col] = signal
        result[f"{col}_MAV"] = signal.abs().rolling(
            window=window, min_periods=1
        ).mean()

        result[f"{col}_RMS"] = np.sqrt(
            signal.pow(2).rolling(
                window=window, min_periods=1
            ).mean()
        )

        result[f"{col}_STD"] = signal.rolling(
            window=window, min_periods=1
        ).std().fillna(0)

        result[f"{col}_Range"] = (
            signal.rolling(window=window, min_periods=1).max()
            - signal.rolling(window=window, min_periods=1).min()
        )

    return result.replace([np.inf, -np.inf], np.nan)

# --------------------------------------------------
# EMG FILTERING
# --------------------------------------------------

def filter_emg(signal, cutoff=20, fs=200, order=4):

    signal = np.asarray(signal, dtype=float)

    if len(signal) < 20:
        return signal

    if not np.isfinite(signal).all():
        return signal

    nyquist = fs / 2

    if cutoff <= 0 or cutoff >= nyquist:
        return signal

    b, a = butter(order, cutoff / nyquist, btype="low")

    try:
        return filtfilt(b, a, signal)
    except ValueError:
        return signal

# --------------------------------------------------
# TRAIN REGRESSION MODEL
# --------------------------------------------------

def train_regression(X, y):

    valid = y.notna() & np.isfinite(y)

    X = X.loc[valid]
    y = y.loc[valid]

    if len(X) < 10:
        raise ValueError("At least 10 labeled samples are required.")

    if y.nunique() < 2:
        raise ValueError("Regression target must contain multiple values.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", RandomForestRegressor(
            n_estimators=150,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "R2": r2_score(y_test, predictions)
    }

    artifact = {
        "model": model,
        "features": list(X.columns)
    }

    joblib.dump(artifact, REG_MODEL_PATH)

    return model, metrics

# --------------------------------------------------
# TRAIN CLASSIFICATION MODEL
# --------------------------------------------------

def train_classification(X, y):

    valid = y.notna() & np.isfinite(X).any(axis=1)

    X = X.loc[valid]
    y = y.loc[valid].astype(str).str.strip().str.title()

    if len(X) < 10:
        raise ValueError("At least 10 labeled samples are required.")

    if set(y.unique()) != {"Rest", "Grasp"}:
        raise ValueError(
            "Gesture labels must contain both Rest and Grasp classes."
        )

    if y.value_counts().min() < 2:
        raise ValueError("Each gesture class needs at least 2 samples.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, pos_label="Grasp",
            zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, pos_label="Grasp",
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, pos_label="Grasp",
            zero_division=0
        ),
        "Confusion Matrix": confusion_matrix(
            y_test, predictions, labels=["Rest", "Grasp"]
        )
    }

    artifact = {
        "model": model,
        "features": list(X.columns)
    }

    joblib.dump(artifact, CLS_MODEL_PATH)

    return model, metrics

# --------------------------------------------------
# LOAD SAVED MODELS
# --------------------------------------------------

def load_saved_models():

    if st.session_state.reg_model is None and os.path.exists(REG_MODEL_PATH):
        artifact = joblib.load(REG_MODEL_PATH)
        st.session_state.reg_model = artifact

    if st.session_state.cls_model is None and os.path.exists(CLS_MODEL_PATH):
        artifact = joblib.load(CLS_MODEL_PATH)
        st.session_state.cls_model = artifact

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">⚡ EMG HAND GESTURE RECOGNITION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Muscle Activity Analysis '
    'and Hand Gesture Classification</div>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚡ EMG ANALYTICS")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Upload EMG Dataset",
        "Signal Analysis",
        "Muscle Activation Prediction",
        "Hand Gesture Classification",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Machine Learning System\n\n"
    "Regression: Muscle Activation\n\n"
    "Classification: Rest vs Grasp"
)

load_saved_models()

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.subheader("Project Dashboard")

    st.write(
        "Upload EMG signals, analyze muscle activity "
        "and recognize hand gestures using Machine Learning."
    )

    data = st.session_state.data

    if data is None:

        st.info("Please upload an EMG CSV dataset to begin.")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("ML Models", "2")

        with col2:
            st.metric("Regression", "Activation %")

        with col3:
            st.metric("Classification", "Rest / Grasp")

    else:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Samples", len(data))

        numeric_cols = data.select_dtypes(include=np.number).columns

        if len(numeric_cols):
            avg_amp = data[numeric_cols[0]].abs().mean()
        else:
            avg_amp = 0

        c2.metric("Average Amplitude", f"{avg_amp:.3f}")

        pred = st.session_state.predictions

        if pred is not None and "Muscle_Activation_Predicted" in pred:
            c3.metric(
                "Average Activation",
                f"{pred['Muscle_Activation_Predicted'].mean():.2f}%"
            )
        else:
            c3.metric("Average Activation", "Not available")

        if pred is not None and "Gesture_Predicted" in pred:
            gesture = pred["Gesture_Predicted"].mode()
            gesture_value = gesture.iloc[0] if len(gesture) else "N/A"
            c4.metric("Dominant Gesture", gesture_value)
        else:
            c4.metric("Dominant Gesture", "Not available")

        st.subheader("Uploaded Dataset Preview")
        st.dataframe(data.head(10), use_container_width=True)

# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

elif page == "Upload EMG Dataset":

    st.subheader("Upload EMG Signal Dataset")

    uploaded_file = st.file_uploader(
        "Choose an EMG CSV file",
        type=["csv"]
    )

    st.caption(
        "Expected example columns: EMG, Amplitude, "
        "Muscle_Activity, Muscle_Activation, Gesture"
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            if data.empty:
                st.error("The uploaded CSV is empty.")
            else:
                st.session_state.data = data
                st.session_state.predictions = None

                st.success("Dataset uploaded successfully!")

                st.write("Dataset Shape:", data.shape)

                st.dataframe(data.head(20), use_container_width=True)

                st.subheader("Dataset Information")

                col1, col2, col3 = st.columns(3)

                col1.metric("Rows", data.shape[0])
                col2.metric("Columns", data.shape[1])
                col3.metric(
                    "Missing Values",
                    int(data.isnull().sum().sum())
                )

                st.subheader("Missing Values")

                st.dataframe(
                    data.isnull().sum().rename("Missing Values"),
                    use_container_width=True
                )

                st.download_button(
                    "Download Uploaded Dataset",
                    data.to_csv(index=False).encode("utf-8"),
                    "emg_dataset.csv",
                    "text/csv"
                )

        except Exception as e:
            st.error(f"CSV upload error: {e}")

    if st.session_state.data is not None:

        if st.button("Clear Uploaded Dataset"):
            st.session_state.data = None
            st.session_state.features = None
            st.session_state.predictions = None
            st.rerun()

# --------------------------------------------------
# SIGNAL ANALYSIS
# --------------------------------------------------

elif page == "Signal Analysis":

    st.subheader("EMG Signal Analysis")

    data = st.session_state.data

    if data is None:
        st.warning("Upload a dataset first.")

    else:

        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()

        if not numeric_cols:
            st.error("No numeric EMG signal columns found.")

        else:

            signal_col = st.selectbox(
                "Select EMG Signal Column",
                numeric_cols
            )

            signal = pd.to_numeric(
                data[signal_col], errors="coerce"
            ).dropna().to_numpy()

            if len(signal) < 2:
                st.error("Insufficient valid signal samples.")
            else:

                sampling_rate = st.number_input(
                    "Sampling Frequency (Hz)",
                    min_value=50,
                    max_value=5000,
                    value=200
                )

                cutoff = st.number_input(
                    "Low-pass Cutoff Frequency (Hz)",
                    min_value=1,
                    max_value=1000,
                    value=20
                )

                filtered = filter_emg(
                    signal,
                    cutoff=cutoff,
                    fs=sampling_rate
                )

                fig, ax = plt.subplots(figsize=(12, 4))

                ax.plot(signal, label="Raw EMG", alpha=0.7)
                ax.plot(filtered, label="Filtered EMG")

                ax.set_title("Raw vs Filtered EMG Signal")
                ax.set_xlabel("Sample Number")
                ax.set_ylabel("Amplitude")
                ax.legend()
                ax.grid(alpha=0.3)

                st.pyplot(fig)
                plt.close(fig)

                mav = np.mean(np.abs(filtered))
                rms = np.sqrt(np.mean(filtered ** 2))
                maximum = np.max(np.abs(filtered))

                c1, c2, c3 = st.columns(3)

                c1.metric("MAV", f"{mav:.4f}")
                c2.metric("RMS", f"{rms:.4f}")
                c3.metric("Maximum Amplitude", f"{maximum:.4f}")

# --------------------------------------------------
# MUSCLE ACTIVATION REGRESSION
# --------------------------------------------------

elif page == "Muscle Activation Prediction":

    st.subheader("Muscle Activation Prediction")

    data = st.session_state.data

    if data is None:
        st.warning("Upload an EMG dataset first.")

    else:

        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()

        target_candidates = [
            c for c in numeric_cols
            if c.lower() in [
                "muscle_activation",
                "muscle_activation_pct",
                "activation_percentage"
            ]
        ]

        target = st.selectbox(
            "Select Muscle Activation Target",
            target_candidates + ["No target - Prediction only"]
        )

        feature_options = [
            c for c in numeric_cols if c != target
        ]

        default_features = [
            c for c in feature_options
            if c.lower() in [
                "emg", "amplitude", "muscle_activity"
            ]
        ]

        selected_features = st.multiselect(
            "Select Input Signal Columns",
            feature_options,
            default=default_features or feature_options
        )

        window = st.slider(
            "Feature Extraction Window",
            min_value=5,
            max_value=100,
            value=25
        )

        if st.button("Train / Predict Muscle Activation"):

            if not selected_features:
                st.error("Select at least one input column.")

            else:
                try:

                    X = create_features(
                        data, selected_features, window
                    )

                    if target != "No target - Prediction only":

                        y = pd.to_numeric(
                            data[target], errors="coerce"
                        )

                        if y.notna().sum() < 10:
                            raise ValueError(
                                "At least 10 valid activation labels are required."
                            )

                        if ((y.dropna() < 0) | (y.dropna() > 100)).any():
                            raise ValueError(
                                "Muscle activation labels must be between 0 and 100."
                            )

                        model, metrics = train_regression(X, y)

                        st.session_state.reg_model = {
                            "model": model,
                            "features": list(X.columns)
                        }

                        st.session_state.reg_metrics = metrics

                        st.success("Regression model trained successfully!")

                        st.write("Regression Performance")

                        c1, c2, c3 = st.columns(3)

                        c1.metric("MAE", f"{metrics['MAE']:.4f}")
                        c2.metric("MSE", f"{metrics['MSE']:.4f}")
                        c3.metric("R² Score", f"{metrics['R2']:.4f}")

                    else:

                        if st.session_state.reg_model is None:
                            raise ValueError(
                                "No trained regression model found. "
                                "Upload labeled training data first."
                            )

                        artifact = st.session_state.reg_model
                        model = artifact["model"]

                        required = artifact["features"]

                        missing = [
                            f for f in required if f not in X.columns
                        ]

                        if missing:
                            raise ValueError(
                                f"Required input features missing: {missing}"
                            )

                    artifact = st.session_state.reg_model

                    prediction = artifact["model"].predict(
                        X[artifact["features"]]
                    )

                    prediction = np.clip(prediction, 0, 100)

                    result = pd.DataFrame({
                        "Muscle_Activation_Predicted": prediction
                    })

                    st.session_state.predictions = result

                    st.success("Muscle activation prediction completed!")

                    st.metric(
                        "Average Muscle Activation",
                        f"{prediction.mean():.2f}%"
                    )

                    fig, ax = plt.subplots(figsize=(11, 4))

                    ax.plot(prediction, label="Predicted Activation")
                    ax.set_xlabel("Sample")
                    ax.set_ylabel("Activation (%)")
                    ax.set_title("Muscle Activation Prediction")
                    ax.set_ylim(0, 100)
                    ax.legend()
                    ax.grid(alpha=0.3)

                    st.pyplot(fig)
                    plt.close(fig)

                    st.dataframe(result.head(20))

                    st.download_button(
                        "Download Activation Predictions",
                        result.to_csv(index=False).encode("utf-8"),
                        "muscle_activation_predictions.csv",
                        "text/csv"
                    )

                except Exception as e:
                    st.error(str(e))

# --------------------------------------------------
# HAND GESTURE CLASSIFICATION
# --------------------------------------------------

elif page == "Hand Gesture Classification":

    st.subheader("Hand Gesture Recognition")

    data = st.session_state.data

    if data is None:
        st.warning("Upload an EMG dataset first.")

    else:

        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()

        target_candidates = [
            c for c in data.columns
            if c.lower() in ["gesture", "hand_gesture", "label"]
        ]

        target = st.selectbox(
            "Select Gesture Target",
            target_candidates + ["No target - Prediction only"]
        )

        selected_features = st.multiselect(
            "Select Numeric Input Features",
            numeric_cols,
            default=[
                c for c in numeric_cols
                if c.lower() in ["emg", "amplitude", "muscle_activity"]
            ] or numeric_cols
        )

        window = st.slider(
            "Gesture Feature Window",
            5, 100, 25,
            key="gesture_window"
        )

        if st.button("Train / Predict Hand Gesture"):

            if not selected_features:
                st.error("Select at least one numeric feature.")

            else:

                try:

                    X = create_features(
                        data, selected_features, window
                    )

                    if target != "No target - Prediction only":

                        y = data[target].astype("string").str.strip().str.title()

                        model, metrics = train_classification(X, y)

                        st.session_state.cls_model = {
                            "model": model,
                            "features": list(X.columns)
                        }

                        st.session_state.cls_metrics = metrics

                        st.success("Classification model trained successfully!")

                        c1, c2, c3, c4 = st.columns(4)

                        c1.metric(
                            "Accuracy",
                            f"{metrics['Accuracy'] * 100:.2f}%"
                        )

                        c2.metric(
                            "Precision",
                            f"{metrics['Precision']:.3f}"
                        )

                        c3.metric(
                            "Recall",
                            f"{metrics['Recall']:.3f}"
                        )

                        c4.metric(
                            "F1 Score",
                            f"{metrics['F1 Score']:.3f}"
                        )

                    else:

                        if st.session_state.cls_model is None:
                            raise ValueError(
                                "No trained classification model found."
                            )

                    artifact = st.session_state.cls_model

                    required = artifact["features"]

                    missing = [
                        f for f in required if f not in X.columns
                    ]

                    if missing:
                        raise ValueError(
                            f"Required input features missing: {missing}"
                        )

                    model = artifact["model"]

                    predictions = model.predict(X[required])

                    result = pd.DataFrame({
                        "Gesture_Predicted": predictions
                    })

                    probabilities = model.predict_proba(X[required])

                    for index, class_name in enumerate(model.classes_):
                        result[
                            f"{class_name}_Probability"
                        ] = probabilities[:, index]

                    st.session_state.predictions = result

                    st.success("Hand gesture prediction completed!")

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Rest Predictions",
                        int((predictions == "Rest").sum())
                    )

                    c2.metric(
                        "Grasp Predictions",
                        int((predictions == "Grasp").sum())
                    )

                    st.subheader("Gesture Prediction Results")

                    st.dataframe(result.head(30), use_container_width=True)

                    counts = pd.Series(predictions).value_counts()

                    fig, ax = plt.subplots(figsize=(7, 4))
                    counts.plot(kind="bar", ax=ax)
                    ax.set_title("Rest vs Grasp Classification")
                    ax.set_xlabel("Gesture")
                    ax.set_ylabel("Number of Predictions")

                    st.pyplot(fig)
                    plt.close(fig)

                    st.download_button(
                        "Download Gesture Predictions",
                        result.to_csv(index=False).encode("utf-8"),
                        "gesture_predictions.csv",
                        "text/csv"
                    )

                except Exception as e:
                    st.error(str(e))

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.subheader("Machine Learning Model Performance")

    st.write("Regression Model")

    reg_metrics = st.session_state.reg_metrics

    if reg_metrics:

        c1, c2, c3 = st.columns(3)

        c1.metric("MAE", f"{reg_metrics['MAE']:.4f}")
        c2.metric("MSE", f"{reg_metrics['MSE']:.4f}")
        c3.metric("R² Score", f"{reg_metrics['R2']:.4f}")

    else:
        st.info("Train a regression model to view its metrics.")

    st.divider()

    st.write("Classification Model")

    cls_metrics = st.session_state.cls_metrics

    if cls_metrics:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{cls_metrics['Accuracy']*100:.2f}%")
        c2.metric("Precision", f"{cls_metrics['Precision']:.3f}")
        c3.metric("Recall", f"{cls_metrics['Recall']:.3f}")
        c4.metric("F1 Score", f"{cls_metrics['F1 Score']:.3f}")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.heatmap(
            cls_metrics["Confusion Matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Rest", "Grasp"],
            yticklabels=["Rest", "Grasp"],
            ax=ax
        )

        ax.set_xlabel("Predicted Gesture")
        ax.set_ylabel("Actual Gesture")
        ax.set_title("Confusion Matrix")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Train a classification model to view its metrics.")

# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.subheader("About the Project")

    st.markdown("""
    ### EMG-Based Hand Gesture Recognition System

    This project uses Electromyography (EMG) signals
    to analyze muscle activity and recognize hand gestures.

    **Input:**
    - EMG Signal CSV
    - Muscle Activity
    - Signal Amplitude

    **Machine Learning Techniques:**

    1. Regression – Predicts Muscle Activation Percentage.
    2. Classification – Recognizes Rest and Grasp gestures.

    **Technologies:**
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - SciPy
    - Matplotlib
    - Plotly

    **Project Applications:**
    - Biomedical Engineering
    - Rehabilitation Monitoring
    - Human-Machine Interaction
    - Assistive Technology
    """)

    st.info(
        "This is a research and educational prototype. "
        "Predictions are not medical diagnoses."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>EMG Hand Gesture Recognition System | "
    "AI & Biomedical Engineering</center>",
    unsafe_allow_html=True
)
