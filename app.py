
import os
import re
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Battery SoH Estimation",
    page_icon="🔋",
    layout="wide"
)


# ==================================================
# 2. PROJECT SETTINGS
# ==================================================

MODEL_PATH = "models/battery_soh_cnn_lstm_v2.keras"
FEATURE_SCALER_PATH = "models/feature_scaler_v2.pkl"
TARGET_SCALER_PATH = "models/target_scaler_v2.pkl"

DATASET_PATH = "dataset/sequence_dataset.npz"

METRICS_PATH = "results/model_metrics_v2.csv"
PREDICTIONS_PATH = "results/test_predictions_v2.csv"

# Exact feature order used by the trained model
FEATURE_NAMES = [
    "Voltage_mean",
    "Voltage_std",
    "Current_mean",
    "Current_std",
    "Temperature_mean",
    "Temperature_std",
    "Current_load_mean",
    "Voltage_load_mean",
    "Time_duration"
]

TIME_STEPS = 10
NUMBER_OF_FEATURES = 9


# ==================================================
# 3. BATTERY CONDITION CLASSIFICATION
# ==================================================

def classify_battery(soh):

    if soh >= 80:

        return (
            "GOOD CONDITION",
            "success",
            "Battery condition is GOOD. You can continue "
            "using this battery. Regular monitoring is recommended."
        )

    elif soh >= 60:

        return (
            "NEEDS REPAIR / INSPECTION",
            "warning",
            "Battery health has decreased. Get the battery "
            "professionally inspected. Repair may be possible "
            "depending on the problem. Plan for replacement "
            "if necessary."
        )

    else:

        return (
            "CRITICAL CONDITION",
            "error",
            "Battery health is critically low. Do not rely on "
            "this battery for normal operation. Arrange a "
            "professional assessment and consider replacing it."
        )


def display_condition(soh):

    status, status_type, recommendation = classify_battery(soh)

    st.subheader("Battery Condition")

    st.metric(
        "Estimated Battery SoH",
        f"{soh:.2f}%"
    )

    progress = max(0, min(100, int(round(soh))))
    st.progress(progress)

    if status_type == "success":

        st.success("🟢 " + status)
        st.success("✅ " + recommendation)

    elif status_type == "warning":

        st.warning("🟡 " + status)
        st.warning("⚠️ " + recommendation)

    else:

        st.error("🔴 " + status)
        st.error("🚨 " + recommendation)

    st.caption(
        "These are project-defined SoH thresholds, not universal "
        "battery safety limits. Professional inspection is needed "
        "for actual battery safety decisions."
    )


# ==================================================
# 4. LOAD TRAINED MODEL AND SCALERS
# ==================================================

@st.cache_resource
def load_components():

    model = load_model(MODEL_PATH)

    feature_scaler = joblib.load(
        FEATURE_SCALER_PATH
    )

    target_scaler = joblib.load(
        TARGET_SCALER_PATH
    )

    return model, feature_scaler, target_scaler


# ==================================================
# 5. LOAD NASA DATASET
# ==================================================

@st.cache_data
def load_dataset():

    data = np.load(DATASET_PATH)

    X = data["X"]
    y = data["y"]
    battery_ids = data["battery_ids"]
    test_ids = data["test_ids"]

    return X, y, battery_ids, test_ids


# ==================================================
# 6. LOAD MODEL EVALUATION RESULTS
# ==================================================

@st.cache_data
def load_results():

    metrics = pd.read_csv(METRICS_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    return metrics, predictions


# ==================================================
# 7. PREDICT SOH FOR ONE SEQUENCE
# ==================================================

def predict_one_sequence(
    sequence,
    model,
    feature_scaler,
    target_scaler
):

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    if sequence.shape != (TIME_STEPS, NUMBER_OF_FEATURES):

        raise ValueError(
            "Input must contain exactly 10 records "
            "and 9 features per record."
        )

    if not np.isfinite(sequence).all():

        raise ValueError(
            "Input contains missing or invalid measurements."
        )

    scaled = feature_scaler.transform(sequence)

    scaled = scaled.reshape(
        1,
        TIME_STEPS,
        NUMBER_OF_FEATURES
    )

    predicted_scaled = model.predict(
        scaled,
        verbose=0
    )

    predicted_soh = target_scaler.inverse_transform(
        predicted_scaled
    )[0][0]

    return float(predicted_soh)


# ==================================================
# 8. PREDICT SOH FOR MULTIPLE NASA RECORDS
# ==================================================

def predict_battery_records(
    indices,
    X,
    model,
    feature_scaler,
    target_scaler
):

    sequences = X[indices]

    number_of_records = sequences.shape[0]

    flattened = sequences.reshape(
        -1,
        NUMBER_OF_FEATURES
    )

    scaled = feature_scaler.transform(
        flattened
    )

    scaled = scaled.reshape(
        number_of_records,
        TIME_STEPS,
        NUMBER_OF_FEATURES
    )

    predicted_scaled = model.predict(
        scaled,
        verbose=0
    )

    predicted_soh = target_scaler.inverse_transform(
        predicted_scaled
    ).flatten()

    return predicted_soh


# ==================================================
# 9. TEST RECORD SORTING
# ==================================================

def record_sort_key(value):

    value = str(value)

    try:
        return (0, float(value))
    except ValueError:
        pass

    numbers = re.findall(r"\d+", value)

    if numbers:
        return (0, int(numbers[-1]))

    return (1, value)


def get_latest_record_index(indices, test_ids):

    return max(
        indices,
        key=lambda i: record_sort_key(test_ids[i])
    )


# ==================================================
# 10. LOAD PROJECT COMPONENTS
# ==================================================

try:

    model, feature_scaler, target_scaler = load_components()

    X, y, battery_ids, test_ids = load_dataset()

    metrics, predictions = load_results()

except Exception as e:

    st.error("Unable to load project files.")

    st.write("Error details:", str(e))

    st.info(
        "Check whether the model, scaler, dataset and "
        "results files are present in their correct folders."
    )

    st.stop()


# Check dataset dimensions

if X.ndim != 3 or X.shape[1:] != (
    TIME_STEPS,
    NUMBER_OF_FEATURES
):

    st.error(
        f"Unexpected dataset shape: {X.shape}. "
        "This application expects sequences of shape (10, 9)."
    )

    st.stop()


# ==================================================
# 11. DASHBOARD HEADER
# ==================================================

st.title(
    "🔋 Lithium-Ion Battery State-of-Health Estimation"
)

st.subheader(
    "CNN-LSTM Based Intelligent Battery Health Monitoring"
)

st.write(
    """
    This AI-based application estimates the State-of-Health (SoH)
    of lithium-ion batteries using a trained CNN-LSTM model.

    Users can analyse batteries from the NASA dataset or provide
    their own measurements through manual entry or CSV upload.
    """
)

st.divider()


# ==================================================
# 12. MAIN METHOD SELECTION
# ==================================================

st.header("1. Choose Input Method")

method_a, method_b = st.tabs([
    "Method A - NASA Dataset",
    "Method B - My Own Battery Data"
])


# ==================================================
# METHOD A: NASA DATASET
# ==================================================

with method_a:

    st.header("NASA Battery Dataset Analysis")

    available_batteries = sorted(
        np.unique(battery_ids).tolist()
    )

    selected_battery = st.selectbox(
        "Select Battery ID",
        available_batteries,
        key="nasa_battery"
    )

    battery_indices = np.where(
        battery_ids == selected_battery
    )[0]

    st.write(
        f"**Selected Battery:** {selected_battery}"
    )

    st.write(
        f"**Available records:** {len(battery_indices)}"
    )

    # ----------------------------------------------
    # INDIVIDUAL TEST RECORD
    # ----------------------------------------------

    st.subheader("Individual Battery Test Prediction")

    available_tests = sorted(
        np.unique(test_ids[battery_indices]).tolist(),
        key=record_sort_key
    )

    selected_test = st.selectbox(
        "Select Test Record",
        available_tests,
        key="nasa_test"
    )

    matching_indices = battery_indices[
        np.where(
            test_ids[battery_indices] == selected_test
        )[0]
    ]

    selected_index = matching_indices[0]

    if st.button(
        "Estimate Selected Test Record",
        type="secondary",
        key="nasa_individual_prediction"
    ):

        try:

            predicted_soh = predict_one_sequence(
                X[selected_index],
                model,
                feature_scaler,
                target_scaler
            )

            actual_soh = float(y[selected_index])

            difference = abs(
                predicted_soh - actual_soh
            )

            st.subheader("Individual Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted SoH",
                f"{predicted_soh:.2f}%"
            )

            col2.metric(
                "Actual SoH",
                f"{actual_soh:.2f}%"
            )

            col3.metric(
                "Prediction Difference",
                f"{difference:.2f}%"
            )

            st.info(
                "This result represents one test record only. "
                "Refer to the overall battery analysis below "
                "for the latest condition of the selected battery."
            )

        except Exception as e:

            st.error("Individual prediction failed.")
            st.write(str(e))


    # ----------------------------------------------
    # OVERALL BATTERY CONDITION
    # ----------------------------------------------

    st.divider()

    st.header("Overall Battery Condition Analysis")

    if st.button(
        "Analyse Complete Battery Condition",
        type="primary",
        key="nasa_overall_analysis"
    ):

        try:

            with st.spinner(
                f"Analysing {selected_battery}..."
            ):

                all_predictions = predict_battery_records(
                    battery_indices,
                    X,
                    model,
                    feature_scaler,
                    target_scaler
                )

            latest_position = get_latest_record_index(
                battery_indices,
                test_ids
            )

            latest_prediction_position = np.where(
                battery_indices == latest_position
            )[0][0]

            latest_soh = float(
                all_predictions[latest_prediction_position]
            )

            average_soh = float(
                np.mean(all_predictions)
            )

            st.session_state["battery_analysis"] = {

                "battery": selected_battery,

                "predictions": all_predictions,

                "indices": battery_indices.copy(),

                "latest_soh": latest_soh,

                "average_soh": average_soh,

                "latest_test": str(test_ids[latest_position])

            }

        except Exception as e:

            st.error("Battery analysis failed.")
            st.write(str(e))


    # ----------------------------------------------
    # DISPLAY OVERALL BATTERY RESULTS
    # ----------------------------------------------

    analysis = st.session_state.get(
        "battery_analysis"
    )

    if (
        analysis is not None
        and analysis["battery"] == selected_battery
    ):

        st.write(
            f"**Battery ID:** {analysis['battery']}"
        )

        st.write(
            f"**Records analysed:** {len(analysis['predictions'])}"
        )

        st.write(
            f"**Latest test record:** {analysis['latest_test']}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Latest Estimated SoH",
            f"{analysis['latest_soh']:.2f}%"
        )

        col2.metric(
            "Average Estimated SoH",
            f"{analysis['average_soh']:.2f}%"
        )

        st.subheader("Current Battery Health")

        progress = max(
            0,
            min(100, int(round(analysis["latest_soh"])))
        )

        st.progress(progress)

        st.subheader("Overall Battery Condition")

        display_condition(
            analysis["latest_soh"]
        )

        # ------------------------------------------
        # BATTERY HISTORY GRAPH
        # ------------------------------------------

        st.subheader("Battery SoH History")

        ordered_indices = sorted(
            analysis["indices"],
            key=lambda i: record_sort_key(test_ids[i])
        )

        ordered_predictions = [
            analysis["predictions"][
                np.where(analysis["indices"] == i)[0][0]
            ]
            for i in ordered_indices
        ]

        history_df = pd.DataFrame({

            "Test Record": [
                str(test_ids[i])
                for i in ordered_indices
            ],

            "Predicted SoH": ordered_predictions

        })

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(
            range(len(history_df)),
            history_df["Predicted SoH"],
            marker="o",
            label="Predicted SoH"
        )

        ax.axhline(
            80,
            linestyle="--",
            label="Good condition threshold"
        )

        ax.axhline(
            60,
            linestyle="--",
            label="Critical condition threshold"
        )

        ax.set_xlabel("Battery Test Records")

        ax.set_ylabel("Predicted SoH (%)")

        ax.set_title(
            f"{selected_battery} Battery Health History"
        )

        ax.legend()
        ax.grid(True)

        st.pyplot(fig)

        plt.close(fig)

        # ------------------------------------------
        # RECORD-BY-RECORD TABLE
        # ------------------------------------------

        st.subheader("Record-by-Record SoH Predictions")

        st.dataframe(
            history_df.reset_index(drop=True),
            hide_index=True,
            width="stretch"
        )


# ==================================================
# METHOD B: MANUAL INPUT AND CSV UPLOAD
# ==================================================

with method_b:

    st.header("My Own Battery Measurements")

    st.write(
        """
        Use this section when you want to estimate the SoH
        of a battery using your own measurement data instead
        of selecting a NASA battery.
        """
    )

    st.info(
        "The trained CNN-LSTM model requires exactly 10 "
        "consecutive measurement records with 9 features "
        "in each record."
    )

    # ----------------------------------------------
    # SHOW REQUIRED FEATURES
    # ----------------------------------------------

    with st.expander("View required measurement columns"):

        for number, feature in enumerate(
            FEATURE_NAMES,
            start=1
        ):

            st.write(f"{number}. {feature}")

        st.write(
            "**Required input shape: 10 rows × 9 columns.**"
        )

    # ----------------------------------------------
    # CSV TEMPLATE DOWNLOAD
    # ----------------------------------------------

    st.subheader("Download CSV Template")

    template_df = pd.DataFrame(
        np.full(
            (TIME_STEPS, NUMBER_OF_FEATURES),
            np.nan
        ),
        columns=FEATURE_NAMES
    )

    csv_template = template_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Battery CSV Template",
        data=csv_template,
        file_name="battery_measurement_template.csv",
        mime="text/csv"
    )

    st.caption(
        "Download the template, fill all 10 rows with your "
        "battery measurements, and upload the completed CSV."
    )

    st.divider()

    # ----------------------------------------------
    # METHOD B OPTION SELECTION
    # ----------------------------------------------

    manual_tab, csv_tab = st.tabs([
        "Manual Measurement Entry",
        "CSV File Upload"
    ])

    # ==============================================
    # B1. MANUAL MEASUREMENT ENTRY
    # ==============================================

    with manual_tab:

        st.subheader("Enter Battery Measurements")

        st.write(
            """
            Enter 10 consecutive sets of battery measurements.
            Each row represents one measurement time step.
            """
        )

        manual_initial_data = pd.DataFrame(
            np.full(
                (TIME_STEPS, NUMBER_OF_FEATURES),
                np.nan
            ),
            columns=FEATURE_NAMES
        )

        manual_df = st.data_editor(
            manual_initial_data,
            num_rows="fixed",
            hide_index=True,
            width="stretch",
            key="manual_battery_editor",
            column_config={

                feature: st.column_config.NumberColumn(
                    feature,
                    help=f"Enter the value for {feature}"
                )

                for feature in FEATURE_NAMES

            }
        )

        if st.button(
            "Predict SoH from Manual Measurements",
            type="primary",
            key="manual_predict"
        ):

            try:

                manual_values = manual_df[
                    FEATURE_NAMES
                ].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if manual_values.shape != (
                    TIME_STEPS,
                    NUMBER_OF_FEATURES
                ):

                    st.error(
                        "Please enter exactly 10 rows and 9 columns."
                    )

                elif manual_values.isnull().values.any():

                    st.error(
                        "Some measurements are empty or invalid. "
                        "Please fill all 90 measurement values."
                    )

                else:

                    manual_array = manual_values.to_numpy(
                        dtype=np.float32
                    )

                    if not np.isfinite(manual_array).all():

                        st.error(
                            "Please enter only valid finite numbers."
                        )

                    else:

                        with st.spinner(
                            "Predicting battery SoH..."
                        ):

                            predicted_soh = predict_one_sequence(
                                manual_array,
                                model,
                                feature_scaler,
                                target_scaler
                            )

                        st.success(
                            "Manual battery prediction completed!"
                        )

                        st.header("Manual Input Prediction Result")

                        display_condition(
                            predicted_soh
                        )

            except Exception as e:

                st.error(
                    "Manual prediction failed."
                )

                st.write("Error details:", str(e))


    # ==============================================
    # B2. CSV FILE UPLOAD
    # ==============================================

    with csv_tab:

        st.subheader("Upload Battery Measurement CSV")

        st.write(
            """
            Upload a CSV file containing 10 measurement rows
            and the 9 required feature columns.
            """
        )

        uploaded_file = st.file_uploader(
            "Choose your battery CSV file",
            type=["csv"],
            key="battery_csv_upload"
        )

        if uploaded_file is not None:

            try:

                uploaded_df = pd.read_csv(
                    uploaded_file
                )

                st.write("Uploaded CSV Preview")

                st.dataframe(
                    uploaded_df.head(10),
                    hide_index=True,
                    width="stretch"
                )

                missing_columns = [
                    feature
                    for feature in FEATURE_NAMES
                    if feature not in uploaded_df.columns
                ]

                if missing_columns:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )

                    st.info(
                        "Please use the downloaded CSV template "
                        "to get the correct column names."
                    )

                elif len(uploaded_df) != TIME_STEPS:

                    st.error(
                        f"Your CSV contains {len(uploaded_df)} rows. "
                        "Exactly 10 measurement rows are required."
                    )

                else:

                    csv_values = uploaded_df[
                        FEATURE_NAMES
                    ].apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    if csv_values.isnull().values.any():

                        st.error(
                            "The CSV contains empty or invalid "
                            "measurement values. Please correct them."
                        )

                    else:

                        csv_array = csv_values.to_numpy(
                            dtype=np.float32
                        )

                        if not np.isfinite(csv_array).all():

                            st.error(
                                "The CSV contains invalid numerical values."
                            )

                        else:

                            st.success(
                                "CSV format and measurement count are valid."
                            )

                            if st.button(
                                "Predict SoH from CSV",
                                type="primary",
                                key="csv_predict"
                            ):

                                with st.spinner(
                                    "Analysing uploaded battery data..."
                                ):

                                    predicted_soh = predict_one_sequence(
                                        csv_array,
                                        model,
                                        feature_scaler,
                                        target_scaler
                                    )

                                st.success(
                                    "CSV battery prediction completed!"
                                )

                                st.header("CSV Prediction Result")

                                display_condition(
                                    predicted_soh
                                )

            except Exception as e:

                st.error(
                    "Unable to process the uploaded CSV file."
                )

                st.write("Error details:", str(e))


st.divider()


# ==================================================
# 13. MODEL EVALUATION RESULTS
# ==================================================

st.header("2. Model Evaluation Results")

try:

    metric_values = dict(
        zip(
            metrics["Metric"],
            metrics["Value"]
        )
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "MAE",
        f'{metric_values["MAE"]:.4f}'
    )

    col2.metric(
        "RMSE",
        f'{metric_values["RMSE"]:.4f}'
    )

    col3.metric(
        "MAPE",
        f'{metric_values["MAPE"]:.2f}%'
    )

    col4.metric(
        "R² Score",
        f'{metric_values["R2"]:.4f}'
    )

    st.caption(
        "These metrics represent the saved CNN-LSTM model evaluation."
    )

except Exception as e:

    st.warning(
        "Unable to display model evaluation metrics."
    )

    st.write(str(e))


st.divider()


# ==================================================
# 14. ACTUAL VS PREDICTED GRAPH
# ==================================================

st.header("3. Actual vs Predicted SoH")

try:

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        predictions["Actual_SoH"].values,
        label="Actual SoH",
        marker="o",
        markersize=3
    )

    ax.plot(
        predictions["Predicted_SoH"].values,
        label="Predicted SoH",
        marker="x",
        markersize=3
    )

    ax.set_xlabel("Test Samples")

    ax.set_ylabel("SoH (%)")

    ax.set_title(
        "CNN-LSTM V2 Battery SoH Estimation"
    )

    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    plt.close(fig)

except Exception as e:

    st.warning(
        "Unable to display actual vs predicted graph."
    )

    st.write(str(e))


st.divider()


# ==================================================
# 15. TRAINING AND VALIDATION LOSS
# ==================================================

st.header("4. Training and Validation Loss")

loss_path = (
    "results/training_validation_loss_v2.png"
)

if os.path.exists(loss_path):

    st.image(
        loss_path,
        caption="CNN-LSTM V2 Training and Validation Loss",
        width="stretch"
    )

else:

    st.info(
        "Training and validation loss graph is not available."
    )


st.divider()


# ==================================================
# 16. BATTERY DEGRADATION GRAPHS
# ==================================================

st.header("5. Battery SoH Degradation Graphs")

battery_images = {

    "B0005": "results/B0005_SoH.png",

    "B0006": "results/B0006_SoH.png",

    "B0007": "results/B0007_SoH.png"

}

selected_graph = st.selectbox(
    "Select Battery for Degradation Graph",
    list(battery_images.keys())
)

image_path = battery_images[selected_graph]

if os.path.exists(image_path):

    st.image(
        image_path,
        caption=f"{selected_graph} SoH Degradation",
        width="stretch"
    )

else:

    st.info(
        "The selected battery graph is not available."
    )


st.divider()


# ==================================================
# 17. BATTERY CONDITION REFERENCE
# ==================================================

st.header("6. Battery Condition Reference")

condition_table = pd.DataFrame({

    "SoH Range": [
        "80% and above",
        "60% to below 80%",
        "Below 60%"
    ],

    "Battery Condition": [
        "GOOD CONDITION",
        "NEEDS REPAIR / INSPECTION",
        "CRITICAL CONDITION"
    ],

    "Recommendation": [
        "Continue using and monitor regularly",
        "Professional inspection and maintenance",
        "Professional assessment and consider replacement"
    ]

})

st.dataframe(
    condition_table,
    hide_index=True,
    width="stretch"
)


st.divider()


# ==================================================
# 18. PROJECT INFORMATION
# ==================================================

st.header("7. Project Information")

st.write(
    """
    **Project:** Lithium-Ion Battery State-of-Health Estimation

    **Model:** Convolutional Neural Network - Long Short-Term Memory (CNN-LSTM)

    **Dataset:** NASA Lithium-Ion Battery Cycling Data

    **Main Output:** Estimated Battery State-of-Health (SoH)

    **Method A:** NASA Dataset Battery Analysis

    **Method B:** Manual Battery Measurement Entry and CSV Upload

    **Additional Feature:** Intelligent Battery Condition Classification

    **Evaluation:** MAE, RMSE, MAPE and R²
    """
)


st.divider()


# ==================================================
# 19. FOOTER
# ==================================================

st.success(
    "Battery SoH Estimation and Intelligent "
    "Battery Condition Monitoring Dashboard Loaded Successfully!"
)

st.caption(
    "The model uses the measurement format and feature scaling "
    "from its training dataset. Predictions on different battery "
    "types or measurement systems require appropriate validation. "
    "SoH estimates do not replace professional battery safety testing."
)
