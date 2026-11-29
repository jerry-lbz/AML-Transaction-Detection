import numpy as np
from scipy.sparse import load_npz
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
import time
import joblib
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
import matplotlib.pyplot as plt
import pandas as pd

# ==================================================
# 1. Data Loading
# ==================================================

print("\n=== 1. Data Loading ===")

# Define the processed data directory
data_dir = Path("data/processed")

# Load the training set
X_train = load_npz(data_dir / "X_train.npz")
y_train = np.load(data_dir / "y_train.npy")

# Load the validation set
X_val = load_npz(data_dir / "X_val.npz")
y_val = np.load(data_dir / "y_val.npy")

# Load feature names
feature_names = np.load(data_dir / "feature_names.npy")

# Check the loaded data
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_val shape:", X_val.shape)
print("y_val shape:", y_val.shape)

print("Number of features:", len(feature_names))



# ==================================================
# 2. Model Initialization
# ==================================================

print("\n=== 2. Model Initialization ===")

# Initialize the random forest classifier
rf_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    random_state=42,
    n_jobs=8,
    verbose=1
)



# ==================================================
# 3. Model Training
# ==================================================

print("\n=== 3. Model Training ===")

# Define the model path
model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "baseline_rf.joblib"

# Check whether a trained model already exists
if model_path.exists():
    rf_model = joblib.load(model_path)
    print("Baseline model loaded successfully.")

else:
    # Record the training start time
    start_time = time.perf_counter()

    # Train the random forest model
    rf_model.fit(X_train, y_train)

    # Calculate the training duration
    end_time = time.perf_counter()
    training_time = end_time - start_time

    print("Model training completed.")
    print(f"Training time: {training_time:.2f} seconds")

    # Save the trained random forest model
    joblib.dump(rf_model, model_path)
    print("Baseline model saved successfully.")




# ==================================================
# 4. Model Prediction
# ==================================================

print("\n=== 4. Model Prediction ===")

# Predict class labels on the validation set
y_val_pred = rf_model.predict(X_val)

# Predict laundering probabilities on the validation set
y_val_prob = rf_model.predict_proba(X_val)[:, 1]

# Display prediction results
print("Predicted labels shape:", y_val_pred.shape)
print("Predicted probabilities shape:", y_val_prob.shape)

# Check the predicted class distribution
print("\nPredicted normal transactions:", np.sum(y_val_pred == 0))
print("Predicted laundering transactions:", np.sum(y_val_pred == 1))



# ==================================================
# 5. Model Evaluation
# ==================================================

print("\n=== 5. Model Evaluation ===")

# Calculate the confusion matrix
cm = confusion_matrix(y_val, y_val_pred)

# Display the confusion matrix
print("Confusion Matrix:")
print(cm)

# Calculate classification metrics
accuracy = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred, zero_division=0)
recall = recall_score(y_val, y_val_pred)
f1 = f1_score(y_val, y_val_pred)

# Display classification metrics
print(f"Accuracy: {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall: {recall:.6f}")
print(f"F1-score: {f1:.6f}")

# Calculate probability-based metrics
roc_auc = roc_auc_score(y_val, y_val_prob)
ap = average_precision_score(y_val, y_val_prob)

# Display probability-based metrics
print(f"ROC-AUC: {roc_auc:.6f}")
print(f"Average Precision: {ap:.6f}")




# ==================================================
# 6. Feature Importance
# ==================================================

print("\n=== 6. Feature Importance ===")

# Extract feature importance scores
importances = rf_model.feature_importances_

# Sort features by importance in descending order
sorted_indices = np.argsort(importances)[::-1]

# Display the top 10 most important features
print("Top 10 Important Features:")

for i in sorted_indices[:10]:
    print(f"{feature_names[i]}: {importances[i]:.6f}")

# Select the top 10 most important features
top_indices = sorted_indices[:10][::-1]

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(feature_names[top_indices], importances[top_indices])
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Top 10 Feature Importance - Baseline Random Forest")
plt.tight_layout()

# Save the figure
plt.savefig("result/baseline_feature_importance.png", dpi=300)
plt.close()



# ==================================================
# 7. Result Saving
# ==================================================

print("\n=== 7. Result Saving ===")

# Create a summary of model performance
results = pd.DataFrame({
    "Model": ["Baseline Random Forest"],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1-score": [f1],
    "ROC-AUC": [roc_auc],
    "Average Precision": [ap]
})

# Save the evaluation results
results.to_csv("result/baseline_metrics.csv", index=False)

print("Baseline evaluation results saved successfully.")