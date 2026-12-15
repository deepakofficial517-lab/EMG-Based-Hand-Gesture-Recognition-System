
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from scipy.signal import butter, filtfilt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="EMG Intelligence | Hand Gesture AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

os.makedirs("models", exist_ok=True)

REG_PATH = "models/regression_model.pkl"
CLS_PATH = "models/classification_model.pkl"

# =====================================================
# SESSION STATE
# =====================================================

defaults = {
    "data": None,
    "signal_col": None,
    "reg_model": None,
    "cls_model": None,
    "reg_metrics": None,
    "cls_metrics": None,
    "reg_predictions": None,
    "cls_predictions": None,
    "raw_signal": None,
    "filtered_signal": None,
    "sampling_rate": 1000
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================================
# LOAD SAVED MODELS
# =====================================================

if st.session_state.reg_model is None and os.path.exists(REG_PATH):
    st.session_state.reg_model = joblib.load(REG_PATH)

if st.session_state.cls_model is None and os.path.exists(CLS_PATH):
    st.session_state.cls_model = joblib.load(CLS_PATH)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #081421;
    color: #edf5ff;
}

[data-testid="stHeader"] {
    background: rgba(8,20,33,0.95);
}

[data-testid="stSidebar"] {
    background: #102338;
    border-right: 1px solid #203d55;
}

[data-testid="stSidebar"] * {
    color: #eaf4ff;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1px;
}

.sub-title {
    color: #8da9c0;
    font-size: 13px;
    margin-bottom: 20px;
}

.section-title {
    color: #eaf5ff;
    font-size: 19px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.metric-box {
    background: linear-gradient(145deg,#142c43,#102338);
    border: 1px solid #294760;
    border-radius: 14px;
    padding: 19px;
    min-height: 125px;
}

.metric-label {
    color: #9db5c9;
    font-size: 12px;
    font-weight: 600;
}

.metric-value {
    color: #42d9e9;
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    color: #829eb5;
    font-size: 11px;
    margin-top: 5px;
}

.panel {
    background: #102338;
    border: 1px solid #294760;
    border-radius: 14px;
    padding: 18px;
}

div[data-testid="stMetric"] {
    background: #142c43;
    padding: 13px;
    border: 1px solid #294760;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #a8bfd1;
}

div[data-testid="stMetricValue"] {
    color: #43d9e9;
}

.stButton > button {
    background: #11b9cb;
    color: #061725;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover {
    background: #55e1ec;
    color: #061725;
}

h1,h2,h3 {
    color: #f0f7ff !important;
}

p, label {
    color: #c1d3e2;
}

[data-testid="stDataFrame"] {
    border: 1px solid #294760;
    border-radius: 10px;
}

hr {
    border-color: #294760;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def metric_card(label, value, note, icon):
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">{icon} &nbsp; {label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def make_features(df, columns, window=25):
    result = pd.DataFrame(index=df.index)

    for col in columns:
        signal = pd.to_numeric(df[col], errors="coerce")

        result[col] = signal

        result[f"{col}_MAV"] = (
            signal.abs().rolling(window, min_periods=1).mean()
        )

        result[f"{col}_RMS"] = np.sqrt(
            signal.pow(2).rolling(window, min_periods=1).mean()
        )

        result[f"{col}_STD"] = (
            signal.rolling(window, min_periods=2).std().fillna(0)
        )

        result[f"{col}_Range"] = (
            signal.rolling(window, min_periods=1).max()
            - signal.rolling(window, min_periods=1).min()
        )

    return result.replace([np.inf, -np.inf], np.nan)


def filter_signal(signal, fs, low=20, high=450):
    signal = np.asarray(signal, dtype=float)

    if len(signal) < 20 or not np.isfinite(signal).all():
        return signal

    nyquist = fs / 2

    low_cut = min(low, nyquist * 0.8)
    high_cut = min(high, nyquist * 0.95)

    if low_cut >= high_cut or low_cut <= 0:
        return signal

    b, a = butter(
        4,
        [low_cut / nyquist, high_cut / nyquist],
        btype="bandpass"
    )

    try:
        return filtfilt(b, a, signal)
    except ValueError:
        return signal


def train_regression(X, y):
    valid = y.notna() & np.isfinite(y)

    X = X.loc[valid]
    y = y.loc[valid]

    if len(X) < 10:
        raise ValueError("At least 10 labeled samples are required.")

    if y.nunique() < 2:
        raise ValueError("Regression target must contain multiple values.")

    if ((y < 0) | (y > 100)).any():
        raise ValueError("Muscle activation labels must be between 0 and 100.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "MSE": mean_squared_error(y_test, pred),
        "R2": r2_score(y_test, pred)
    }

    artifact = {
        "model": model,
        "features": list(X.columns)
    }

    joblib.dump(artifact, REG_PATH)

    return artifact, metrics


def train_classifier(X, y):
    y = y.astype("string").str.strip().str.title()

    valid = y.notna() & np.isfinite(X).any(axis=1)
    X = X.loc[valid]
    y = y.loc[valid].astype(str)

    if set(y.unique()) != {"Rest", "Grasp"}:
        raise ValueError("Dataset must contain both Rest and Grasp labels.")

    if len(X) < 10 or y.value_counts().min() < 2:
        raise ValueError("Need at least 10 samples and 2 per gesture class.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(
            y_test, pred, pos_label="Grasp", zero_division=0
        ),
        "Recall": recall_score(
            y_test, pred, pos_label="Grasp", zero_division=0
        ),
        "F1": f1_score(
            y_test, pred, pos_label="Grasp", zero_division=0
        ),
        "Matrix": confusion_matrix(
            y_test, pred, labels=["Rest", "Grasp"]
        )
    }

    artifact = {
        "model": model,
        "features": list(X.columns)
    }

    joblib.dump(artifact, CLS_PATH)

    return artifact, metrics


def prediction_features(data, features, window):
    return make_features(data, features, window)


def chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="#102338",
        plot_bgcolor="#102338",
        font_color="#eaf5ff",
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis=dict(
            gridcolor="#294760",
            zerolinecolor="#294760"
        ),
        yaxis=dict(
            gridcolor="#294760",
            zerolinecolor="#294760"
        )
    )
    return fig


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("## ⚡ EMG INTELLIGENCE")
    st.caption("BIOMEDICAL AI ANALYTICS")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Upload Dataset",
            "Signal Analysis",
            "Muscle Activation",
            "Gesture Recognition",
            "Model Performance",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    data_ready = st.session_state.data is not None
    reg_ready = st.session_state.reg_model is not None
    cls_ready = st.session_state.cls_model is not None

    st.write("Dataset:", "🟢 Loaded" if data_ready else "⚪ Waiting")
    st.write("Regression:", "🟢 Ready" if reg_ready else "⚪ Not trained")
    st.write("Classification:", "🟢 Ready" if cls_ready else "⚪ Not trained")

    st.divider()
    st.caption("EMG HAND GESTURE RECOGNITION")
    st.caption("AI | MACHINE LEARNING | BME")


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">EMG Intelligence Platform</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Electromyography Signal Analytics '
    '| Muscle Activation | Hand Gesture Recognition</div>',
    unsafe_allow_html=True
)

# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("### Overview Dashboard")

    data = st.session_state.data
    reg_pred = st.session_state.reg_predictions
    cls_pred = st.session_state.cls_predictions

    total_samples = len(data) if data is not None else 0

    if data is not None:
        numeric = data.select_dtypes(include=np.number)
        avg_amp = (
            numeric.abs().mean().mean()
            if not numeric.empty else 0
        )
    else:
        avg_amp = 0

    activation = (
        f"{reg_pred['Muscle_Activation'].mean():.2f}%"
        if reg_pred is not None else "N/A"
    )

    gesture = (
        cls_pred["Predicted_Gesture"].mode().iloc[0]
        if cls_pred is not None and not cls_pred.empty
        else "N/A"
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL EMG SAMPLES",
            f"{total_samples:,}",
            "Uploaded signal records",
            "◈"
        )

    with c2:
        metric_card(
            "MUSCLE ACTIVATION",
            activation,
            "Regression prediction",
            "⚡"
        )

    with c3:
        metric_card(
            "HAND GESTURE",
            gesture,
            "Classification output",
            "✋"
        )

    with c4:
        metric_card(
            "SIGNAL AMPLITUDE",
            f"{avg_amp:.4f}" if data is not None else "N/A",
            "Mean absolute numeric value",
            "∿"
        )

    st.markdown("### EMG Signal Monitoring")

    if data is None:
        st.info("Upload your EMG CSV dataset to view the signal dashboard.")

    else:
        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()

        if numeric_cols:
            signal_col = st.selectbox(
                "Choose signal channel",
                numeric_cols,
                key="dashboard_signal"
            )

            signal = pd.to_numeric(
                data[signal_col], errors="coerce"
            ).dropna().to_numpy()

            if len(signal):
                filtered = filter_signal(
                    signal,
                    st.session_state.sampling_rate
                )

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    y=signal,
                    mode="lines",
                    name="Raw EMG",
                    line=dict(color="#42d9e9", width=1)
                ))

                fig.add_trace(go.Scatter(
                    y=filtered,
                    mode="lines",
                    name="Filtered EMG",
                    line=dict(color="#f3a94b", width=1.5)
                ))

                fig.update_layout(
                    title="Raw vs Filtered EMG Waveform",
                    xaxis_title="Sample Number",
                    yaxis_title="Amplitude",
                    legend=dict(orientation="h", y=1.12)
                )

                st.plotly_chart(
                    chart_layout(fig, 400),
                    use_container_width=True
                )

    st.markdown("### Prediction Summary")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Muscle Activation")

        if reg_pred is not None:
            fig = px.line(
                reg_pred,
                y="Muscle_Activation",
                title="Activation Trend",
                labels={"Muscle_Activation": "Activation (%)"}
            )
            fig.update_traces(line_color="#42d9e9")
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(
                chart_layout(fig, 300),
                use_container_width=True
            )
        else:
            st.info("Run regression prediction to display results.")

    with right:
        st.markdown("#### Gesture Distribution")

        if cls_pred is not None:
            counts = cls_pred["Predicted_Gesture"].value_counts().reset_index()
            counts.columns = ["Gesture", "Count"]

            fig = px.pie(
                counts,
                names="Gesture",
                values="Count",
                hole=0.65,
                title="Rest vs Grasp"
            )

            fig.update_traces(
                marker=dict(colors=["#42d9e9", "#f3a94b"])
            )

            st.plotly_chart(
                chart_layout(fig, 300),
                use_container_width=True
            )
        else:
            st.info("Run classification to display gesture results.")

# =====================================================
# UPLOAD DATASET
# =====================================================

elif page == "Upload Dataset":

    st.markdown("### EMG Dataset Management")

    st.markdown(
        '<div class="panel">Upload your Electromyography signal '
        'CSV dataset for AI analysis.</div>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Choose EMG CSV file",
        type=["csv"],
        key="emg_upload"
    )

    fs = st.number_input(
        "Sampling Frequency (Hz)",
        min_value=50,
        max_value=10000,
        value=1000,
        step=50
    )

    st.session_state.sampling_rate = fs

    st.download_button(
        "Download Sample CSV Template",
        data=(
            "EMG,Amplitude,Muscle_Activity,Muscle_Activation,Gesture\n"
            "0.12,0.45,0.32,25,Rest\n"
            "0.65,0.78,0.71,75,Grasp\n"
        ),
        file_name="sample_emg_template.csv",
        mime="text/csv"
    )

    if uploaded is not None:
        try:
            new_data = pd.read_csv(uploaded)

            if new_data.empty:
                st.error("Uploaded CSV is empty.")
            else:
                st.session_state.data = new_data
                st.session_state.reg_predictions = None
                st.session_state.cls_predictions = None

                st.success("EMG dataset uploaded successfully!")

        except Exception as e:
            st.error(f"Unable to read CSV: {e}")

    data = st.session_state.data

    if data is not None:
        st.markdown("#### Dataset Information")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Samples", len(data))
        c2.metric("Total Columns", len(data.columns))
        c3.metric("Missing Values", int(data.isna().sum().sum()))

        st.markdown("#### Dataset Preview")
        st.dataframe(data.head(30), use_container_width=True)

        st.markdown("#### Column Information")

        info = pd.DataFrame({
            "Column": data.columns,
            "Data Type": data.dtypes.astype(str).values,
            "Missing Values": data.isna().sum().values
        })

        st.dataframe(info, use_container_width=True)

        st.download_button(
            "Download Dataset",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name="uploaded_emg.csv",
            mime="text/csv"
        )

        if st.button("Remove Dataset"):
            st.session_state.data = None
            st.session_state.reg_predictions = None
            st.session_state.cls_predictions = None
            st.rerun()

# =====================================================
# SIGNAL ANALYSIS
# =====================================================

elif page == "Signal Analysis":

    st.markdown("### EMG Signal Processing")

    data = st.session_state.data

    if data is None:
        st.warning("Upload a dataset first.")

    else:
        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()

        if not numeric_cols:
            st.error("No numeric signal columns found.")

        else:
            col = st.selectbox("Select EMG Signal", numeric_cols)

            fs = st.number_input(
                "Sampling Frequency (Hz)",
                min_value=50,
                max_value=10000,
                value=int(st.session_state.sampling_rate)
            )

            st.session_state.sampling_rate = fs

            signal = pd.to_numeric(
                data[col], errors="coerce"
            ).dropna().to_numpy()

            if len(signal) < 20:
                st.warning("At least 20 valid samples are required.")
            else:
                filtered = filter_signal(signal, fs)

                st.session_state.raw_signal = signal
                st.session_state.filtered_signal = filtered

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    y=signal,
                    name="Raw Signal",
                    line=dict(color="#42d9e9")
                ))

                fig.add_trace(go.Scatter(
                    y=filtered,
                    name="Filtered Signal",
                    line=dict(color="#f3a94b")
                ))

                fig.update_layout(
                    title="EMG Signal Comparison",
                    xaxis_title="Samples",
                    yaxis_title="Amplitude"
                )

                st.plotly_chart(
                    chart_layout(fig, 420),
                    use_container_width=True
                )

                mav = np.mean(np.abs(filtered))
                rms = np.sqrt(np.mean(filtered ** 2))
                peak = np.max(np.abs(filtered))

                a, b, c = st.columns(3)

                a.metric("Mean Absolute Value", f"{mav:.5f}")
                b.metric("RMS Value", f"{rms:.5f}")
                c.metric("Peak Amplitude", f"{peak:.5f}")

                st.caption(
                    "Filtering: Butterworth band-pass, 20–450 Hz "
                    "or adjusted to the available Nyquist frequency."
                )

# =====================================================
# REGRESSION
# =====================================================

elif page == "Muscle Activation":

    st.markdown("### Muscle Activation Analysis")
    st.caption("Regression Model | Muscle Activation Percentage")

    data = st.session_state.data

    if data is None:
        st.warning("Upload a dataset first.")

    else:
        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()

        if not numeric_cols:
            st.error("Numeric input columns are required.")

        else:
            targets = [
                c for c in numeric_cols
                if c.lower() in [
                    "muscle_activation",
                    "muscle_activation_pct",
                    "activation_percentage"
                ]
            ]

            target = st.selectbox(
                "Regression Target",
                targets + ["No target - Use saved model"]
            )

            default_features = [
                c for c in numeric_cols
                if c != target and c.lower() in [
                    "emg", "amplitude", "muscle_activity"
                ]
            ]

            features = st.multiselect(
                "Input Signal Columns",
                [c for c in numeric_cols if c != target],
                default=default_features or [
                    c for c in numeric_cols if c != target
                ],
                key="reg_features"
            )

            window = st.slider(
                "Feature Window Size",
                5, 100, 25,
                key="reg_window"
            )

            if st.button("RUN MUSCLE ACTIVATION MODEL", use_container_width=True):

                if not features:
                    st.error("Select at least one input feature.")

                else:
                    try:
                        X = make_features(data, features, window)

                        if target != "No target - Use saved model":
                            y = pd.to_numeric(data[target], errors="coerce")

                            artifact, metrics = train_regression(X, y)

                            st.session_state.reg_model = artifact
                            st.session_state.reg_metrics = metrics

                            st.success("Regression model trained and saved.")

                        artifact = st.session_state.reg_model

                        if artifact is None:
                            raise ValueError(
                                "No trained regression model. "
                                "Upload labeled training data first."
                            )

                        required = artifact["features"]

                        if not set(required).issubset(X.columns):
                            raise ValueError(
                                "Input features do not match the saved model. "
                                "Train again using the correct columns."
                            )

                        predictions = np.clip(
                            artifact["model"].predict(X[required]),
                            0, 100
                        )

                        result = pd.DataFrame({
                            "Muscle_Activation": predictions
                        })

                        st.session_state.reg_predictions = result

                        st.success("Activation prediction completed!")

                    except Exception as e:
                        st.error(str(e))

            result = st.session_state.reg_predictions

            if result is not None:
                average = result["Muscle_Activation"].mean()

                a, b = st.columns([1, 2])

                with a:
                    st.metric("Average Activation", f"{average:.2f}%")

                    gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=average,
                        number={"suffix": "%"},
                        title={"text": "Muscle Activation"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#42d9e9"},
                            "bgcolor": "#102338",
                            "steps": [
                                {"range": [0, 30], "color": "#294760"},
                                {"range": [30, 70], "color": "#1c526a"},
                                {"range": [70, 100], "color": "#147c89"}
                            ]
                        }
                    ))

                    gauge.update_layout(
                        height=280,
                        paper_bgcolor="#102338",
                        font_color="white"
                    )

                    st.plotly_chart(gauge, use_container_width=True)

                with b:
                    fig = px.line(
                        result,
                        y="Muscle_Activation",
                        title="Muscle Activation Trend"
                    )

                    fig.update_traces(line_color="#42d9e9")
                    fig.update_yaxes(range=[0, 100])

                    st.plotly_chart(
                        chart_layout(fig, 350),
                        use_container_width=True
                    )

                st.dataframe(result.head(30), use_container_width=True)

                st.download_button(
                    "Download Regression Results",
                    result.to_csv(index=False).encode("utf-8"),
                    "muscle_activation_results.csv",
                    "text/csv"
                )

# =====================================================
# CLASSIFICATION
# =====================================================

elif page == "Gesture Recognition":

    st.markdown("### Hand Gesture Recognition")
    st.caption("Classification Model | Rest vs Grasp")

    data = st.session_state.data

    if data is None:
        st.warning("Upload a dataset first.")

    else:
        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()

        targets = [
            c for c in data.columns
            if c.lower() in ["gesture", "hand_gesture", "label"]
        ]

        if not numeric_cols:
            st.error("Numeric input features are required.")

        else:
            target = st.selectbox(
                "Gesture Label Column",
                targets + ["No target - Use saved model"]
            )

            features = st.multiselect(
                "Select EMG Input Features",
                numeric_cols,
                default=[
                    c for c in numeric_cols
                    if c.lower() in [
                        "emg", "amplitude", "muscle_activity"
                    ]
                ] or numeric_cols,
                key="cls_features"
            )

            window = st.slider(
                "Feature Window Size",
                5, 100, 25,
                key="cls_window"
            )

            if st.button("RUN GESTURE CLASSIFICATION", use_container_width=True):

                if not features:
                    st.error("Select at least one numeric feature.")

                else:
                    try:
                        X = make_features(data, features, window)

                        if target != "No target - Use saved model":
                            y = data[target]

                            artifact, metrics = train_classifier(X, y)

                            st.session_state.cls_model = artifact
                            st.session_state.cls_metrics = metrics

                            st.success(
                                "Classification model trained and saved."
                            )

                        artifact = st.session_state.cls_model

                        if artifact is None:
                            raise ValueError(
                                "No trained classification model found."
                            )

                        required = artifact["features"]

                        if not set(required).issubset(X.columns):
                            raise ValueError(
                                "Input features do not match saved model. "
                                "Train again using the correct columns."
                            )

                        model = artifact["model"]

                        pred = model.predict(X[required])
                        probs = model.predict_proba(X[required])

                        result = pd.DataFrame({
                            "Predicted_Gesture": pred
                        })

                        for i, class_name in enumerate(model.classes_):
                            result[f"{class_name}_Probability"] = probs[:, i]

                        st.session_state.cls_predictions = result

                        st.success("Gesture recognition completed!")

                    except Exception as e:
                        st.error(str(e))

            result = st.session_state.cls_predictions

            if result is not None:
                rest_count = int(
                    (result["Predicted_Gesture"] == "Rest").sum()
                )

                grasp_count = int(
                    (result["Predicted_Gesture"] == "Grasp").sum()
                )

                a, b = st.columns(2)

                a.metric("REST DETECTED", rest_count)
                b.metric("GRASP DETECTED", grasp_count)

                counts = result["Predicted_Gesture"].value_counts().reset_index()
                counts.columns = ["Gesture", "Samples"]

                fig = px.bar(
                    counts,
                    x="Gesture",
                    y="Samples",
                    color="Gesture",
                    title="Gesture Classification Distribution",
                    color_discrete_map={
                        "Rest": "#42d9e9",
                        "Grasp": "#f3a94b"
                    }
                )

                st.plotly_chart(
                    chart_layout(fig, 330),
                    use_container_width=True
                )

                st.markdown("#### Prediction Probabilities")
                st.dataframe(result.head(30), use_container_width=True)

                st.download_button(
                    "Download Gesture Results",
                    result.to_csv(index=False).encode("utf-8"),
                    "gesture_recognition_results.csv",
                    "text/csv"
                )

# =====================================================
# MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.markdown("### Machine Learning Performance")

    reg = st.session_state.reg_metrics
    cls = st.session_state.cls_metrics

    st.markdown("#### Regression Performance")

    if reg:
        a, b, c = st.columns(3)

        a.metric("MAE", f"{reg['MAE']:.4f}")
        b.metric("MSE", f"{reg['MSE']:.4f}")
        c.metric("R² Score", f"{reg['R2']:.4f}")
    else:
        st.info("Train the regression model to view its performance.")

    st.divider()

    st.markdown("#### Classification Performance")

    if cls:
        a, b, c, d = st.columns(4)

        a.metric("Accuracy", f"{cls['Accuracy']*100:.2f}%")
        b.metric("Precision", f"{cls['Precision']:.3f}")
        c.metric("Recall", f"{cls['Recall']:.3f}")
        d.metric("F1 Score", f"{cls['F1']:.3f}")

        fig = px.imshow(
            cls["Matrix"],
            text_auto=True,
            x=["Rest", "Grasp"],
            y=["Rest", "Grasp"],
            color_continuous_scale="Teal",
            labels={
                "x": "Predicted Gesture",
                "y": "Actual Gesture",
                "color": "Samples"
            },
            title="Confusion Matrix"
        )

        st.plotly_chart(
            chart_layout(fig, 380),
            use_container_width=True
        )

    else:
        st.info("Train the classification model to view its performance.")

# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.markdown("### About EMG Intelligence")

    st.markdown("""
    <div class="panel">
        <h3>EMG-Based Hand Gesture Recognition System</h3>
        <p>
        This biomedical AI application analyzes Electromyography
        signals to estimate muscle activation and recognize hand gestures.
        </p>
        <hr>
        <h4>Input Data</h4>
        <ul>
            <li>EMG Signal CSV</li>
            <li>Muscle Activity</li>
            <li>Signal Amplitude</li>
        </ul>
        <h4>Machine Learning Outputs</h4>
        <ul>
            <li>Regression: Muscle Activation Percentage</li>
            <li>Classification: Rest vs Grasp</li>
        </ul>
        <h4>Technology Stack</h4>
        <p>Python | Streamlit | Scikit-learn | Pandas | NumPy | Plotly</p>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "This application is an educational research prototype, "
        "not a medical diagnostic device."
    )

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#7795ad;font-size:12px;">
    EMG INTELLIGENCE PLATFORM |
    BIOMEDICAL ENGINEERING & ARTIFICIAL INTELLIGENCE
    </div>
    """,
    unsafe_allow_html=True
)
