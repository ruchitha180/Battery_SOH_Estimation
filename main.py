
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

data = np.load("dataset/sequence_dataset.npz")

X = data["X"]
y = data["y"]
battery_ids = data["battery_ids"]

print("\nCNN-LSTM V2 MODEL TRAINING")
print("=" * 55)

train_mask = np.isin(battery_ids, ["B0005", "B0006"])
val_mask = battery_ids == "B0007"
test_mask = battery_ids == "B0018"

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 2. FEATURE SCALING
# --------------------------------------------------

feature_scaler = StandardScaler()

feature_scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

def scale_sequences(values):
    shape = values.shape
    values = feature_scaler.transform(
        values.reshape(-1, shape[-1])
    )
    return values.reshape(shape)

X_train = scale_sequences(X_train)
X_val = scale_sequences(X_val)
X_test = scale_sequences(X_test)

# --------------------------------------------------
# 3. TARGET SCALING
# --------------------------------------------------

target_scaler = StandardScaler()

y_train_scaled = target_scaler.fit_transform(
    y_train.reshape(-1, 1)
).flatten()

y_val_scaled = target_scaler.transform(
    y_val.reshape(-1, 1)
).flatten()

# Give additional importance to high-SoH training samples
sample_weights = np.ones(len(y_train))

sample_weights[y_train >= 80] = 1.5
sample_weights[y_train > 90] = 2.5

# --------------------------------------------------
# 4. BUILD CNN-LSTM MODEL
# --------------------------------------------------

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    Conv1D(filters=32, kernel_size=3, activation="relu"),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

print("\nMODEL SUMMARY")
model.summary()

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=6,
    min_lr=0.00001
)

# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

history = model.fit(
    X_train,
    y_train_scaled,
    validation_data=(X_val, y_val_scaled),
    sample_weight=sample_weights,
    epochs=150,
    batch_size=16,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# --------------------------------------------------
# 6. PREDICTION
# --------------------------------------------------

predictions_scaled = model.predict(
    X_test, verbose=0
).flatten()

predictions = target_scaler.inverse_transform(
    predictions_scaled.reshape(-1, 1)
).flatten()

# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mape = mean_absolute_percentage_error(y_test, predictions) * 100
r2 = r2_score(y_test, predictions)

print("\nV2 MODEL EVALUATION RESULTS")
print("=" * 55)
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAPE : {mape:.4f}%")
print(f"R2   : {r2:.4f}")

# --------------------------------------------------
# 8. SAVE V2 MODEL AND SCALERS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

model.save("models/battery_soh_cnn_lstm_v2.keras")

joblib.dump(
    feature_scaler,
    "models/feature_scaler_v2.pkl"
)

joblib.dump(
    target_scaler,
    "models/target_scaler_v2.pkl"
)

# --------------------------------------------------
# 9. SAVE PREDICTIONS AND METRICS
# --------------------------------------------------

results = pd.DataFrame({
    "Battery_ID": battery_ids[test_mask],
    "Actual_SoH": y_test,
    "Predicted_SoH": predictions
})

results["Error"] = (
    results["Predicted_SoH"] - results["Actual_SoH"]
)

results.to_csv(
    "results/test_predictions_v2.csv",
    index=False
)

metrics = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "MAPE", "R2"],
    "Value": [mae, rmse, mape, r2]
})

metrics.to_csv(
    "results/model_metrics_v2.csv",
    index=False
)

# --------------------------------------------------
# 10. ACTUAL VS PREDICTED GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(y_test, label="Actual SoH", marker="o")
plt.plot(predictions, label="Predicted SoH", marker="x")

plt.title("CNN-LSTM V2 Battery SoH Estimation")
plt.xlabel("Test Samples")
plt.ylabel("SoH (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("results/actual_vs_predicted_v2.png")
plt.close()

# --------------------------------------------------
# 11. TRAINING AND VALIDATION LOSS GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN-LSTM V2 Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Scaled Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("results/training_validation_loss_v2.png")
plt.close()

# --------------------------------------------------
# 12. FINAL STATUS
# --------------------------------------------------

print("\nV2 TRAINING COMPLETED SUCCESSFULLY!")
print("Model: models/battery_soh_cnn_lstm_v2.keras")
print("Predictions: results/test_predictions_v2.csv")
print("Metrics: results/model_metrics_v2.csv")
print("Graphs saved in results folder.")
