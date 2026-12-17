
import numpy as np
import pandas as pd
import os

# Load the prepared NASA dataset
data = np.load("dataset/sequence_dataset.npz")

X = data["X"]
battery_ids = data["battery_ids"]

# Select battery B0005
battery_name = "B0005"

# Handle battery IDs stored as strings or bytes
battery_names = [
    item.decode("utf-8") if isinstance(item, bytes) else str(item)
    for item in battery_ids
]

# Find the first available B0005 sequence
indices = [
    i for i, name in enumerate(battery_names)
    if name == battery_name
]

if not indices:
    raise ValueError("B0005 was not found in the dataset.")

selected_index = indices[0]

# Extract its 10 measurement steps
sequence = X[selected_index]

# Use the exact feature names expected by the model
columns = [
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

# Create CSV
df = pd.DataFrame(
    sequence,
    columns=columns
)

os.makedirs("results", exist_ok=True)

output_path = "results/battery_sample_B0005.csv"

df.to_csv(output_path, index=False)

print("Sample CSV created successfully!")
print("Battery:", battery_name)
print("Number of rows:", len(df))
print("Number of features:", len(columns))
print("Saved at:", output_path)

print("\nCSV Preview:")
print(df)
