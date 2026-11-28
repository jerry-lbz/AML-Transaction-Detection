import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import csr_matrix, hstack, save_npz
from pathlib import Path
import joblib

# ==================================================
# 1. Data Loading
# ==================================================

print("\n=== 1. Data Loading ===")

# Load the full dataset
full_df = pd.read_csv(
    "data/HI-Small_Trans.csv",
    dtype={"From Bank": str, "To Bank": str}
)

print("Dataset shape:", full_df.shape)



# ==================================================
# 2. Data Cleaning
# ==================================================

print("\n=== 2. Data Cleaning ===")

# Remove duplicate rows
full_df = full_df.drop_duplicates()

print("Dataset shape after cleaning:", full_df.shape)



# ==================================================
# 3. Feature Selection
# ==================================================

print("\n=== 3. Feature Selection ===")

# Select relevant features and target
selected_columns = [
    "Timestamp",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering"
]

model_df = full_df[selected_columns].copy()

# Release the original dataset from memory
del full_df   #release RAM

print("Selected dataset shape:", model_df.shape)



# ==================================================
# 4. Feature Extraction
# ==================================================

print("\n=== 4. Feature Extraction ===")

# Convert timestamps to datetime format
model_df["Timestamp"] = pd.to_datetime(model_df["Timestamp"])

# Extract the transaction hour
model_df["Hour"] = model_df["Timestamp"].dt.hour

print("Dataset shape after feature extraction:", model_df.shape)



# ==================================================
# 5. Dataset Splitting
# ==================================================

print("\n=== 5. Dataset Splitting ===")

# Sort transactions chronologically
model_df = model_df.sort_values("Timestamp")

# Calculate splitting positions
train_end = int(len(model_df) * 0.7)
val_end = int(len(model_df) * 0.85)

# Determine the timestamp boundaries
train_cutoff = model_df.iloc[train_end]["Timestamp"]
val_cutoff = model_df.iloc[val_end]["Timestamp"]

# Split the dataset by timestamp
train_df = model_df[model_df["Timestamp"] < train_cutoff]

val_df = model_df[
    (model_df["Timestamp"] >= train_cutoff) &
    (model_df["Timestamp"] < val_cutoff)
]

test_df = model_df[model_df["Timestamp"] >= val_cutoff]

# Display dataset shapes
print("Training set:", train_df.shape)
print("Validation set:", val_df.shape)
print("Test set:", test_df.shape)

# Check class distribution in each dataset
print("\nTraining class distribution:")
print(train_df["Is Laundering"].value_counts())

print("\nValidation class distribution:")
print(val_df["Is Laundering"].value_counts())

print("\nTest class distribution:")
print(test_df["Is Laundering"].value_counts())

# Check the chronological boundaries
print("\nTraining end:", train_df["Timestamp"].max())
print("Validation start:", val_df["Timestamp"].min())
print("Validation end:", val_df["Timestamp"].max())
print("Test start:", test_df["Timestamp"].min())



# ==================================================
# 6. Categorical Encoding
# ==================================================

print("\n=== 6. Categorical Encoding ===")

# Separate input features and target labels
X_train = train_df.drop(columns=["Timestamp", "Is Laundering"])
y_train = train_df["Is Laundering"]

X_val = val_df.drop(columns=["Timestamp", "Is Laundering"])
y_val = val_df["Is Laundering"]

X_test = test_df.drop(columns=["Timestamp", "Is Laundering"])
y_test = test_df["Is Laundering"]


# Define categorical and numerical features
categorical_features = [
    "Receiving Currency",
    "Payment Currency",
    "Payment Format"
]

numerical_features = [
    "Amount Received",
    "Amount Paid",
    "Hour"
]

# Initialize the one-hot encoder
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True,
    dtype=np.float32
)

# Fit the encoder on the training set
X_train_cat = encoder.fit_transform(
    X_train[categorical_features]
)

# Transform the validation and test sets
X_val_cat = encoder.transform(
    X_val[categorical_features]
)

X_test_cat = encoder.transform(
    X_test[categorical_features]
)



# Extract numerical features
X_train_num = csr_matrix(
    X_train[numerical_features].to_numpy(dtype=np.float32)
)

X_val_num = csr_matrix(
    X_val[numerical_features].to_numpy(dtype=np.float32)
)

X_test_num = csr_matrix(
    X_test[numerical_features].to_numpy(dtype=np.float32)
)

# Combine numerical and categorical features
X_train_encoded = hstack(
    [X_train_num, X_train_cat], format="csr"
)

X_val_encoded = hstack(
    [X_val_num, X_val_cat], format="csr"
)

X_test_encoded = hstack(
    [X_test_num, X_test_cat], format="csr"
)

# Display final encoded dataset shapes
print("\nFinal encoded dataset shapes:")
print("X_train_encoded:", X_train_encoded.shape)
print("X_val_encoded:", X_val_encoded.shape)
print("X_test_encoded:", X_test_encoded.shape)

# Combine numerical and categorical feature names
feature_names = numerical_features + list(
    encoder.get_feature_names_out(categorical_features)
)

print("\nTotal number of features:", len(feature_names))

print("Final feature names:", feature_names)



# ==================================================
# 7. Data Saving
# ==================================================

print("\n=== 7. Data Saving ===")

# Create the output directory
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Save encoded feature matrices
save_npz(output_dir / "X_train.npz", X_train_encoded)
save_npz(output_dir / "X_val.npz", X_val_encoded)
save_npz(output_dir / "X_test.npz", X_test_encoded)

# Save target labels
np.save(output_dir / "y_train.npy", y_train.to_numpy())
np.save(output_dir / "y_val.npy", y_val.to_numpy())
np.save(output_dir / "y_test.npy", y_test.to_numpy())

# Save feature names
np.save(output_dir / "feature_names.npy", np.array(feature_names))

# Save the fitted one-hot encoder
joblib.dump(encoder, output_dir / "encoder.joblib")

# Display the saving result
print("\nPreprocessed data saved successfully.")
print("Output directory:", output_dir.resolve())