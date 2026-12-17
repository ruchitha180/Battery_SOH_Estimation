import os
import joblib
from tensorflow.keras.models import load_model

model_path = "models/battery_soh_cnn_lstm.keras"
scaler_path = "models/feature_scaler.pkl"

if os.path.exists(model_path) and os.path.exists(scaler_path):
    model = load_model(model_path)
    scaler = joblib.load(scaler_path)

    print("MODEL LOADED SUCCESSFULLY!")
    print("SCALER LOADED SUCCESSFULLY!")
    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)
else:
    print("Model or scaler file not found!")