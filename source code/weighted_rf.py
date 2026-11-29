import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

# ==================================================
# 1. Data Loading
# ==================================================

print("\n=== 1. Data Loading ===")

data_dir = Path("data/processed")

# Load training and validation datasets
X_train = load_npz(data_dir / "X_train.npz")
y_train = np.load(data_dir / "y_train.npy")

X_val = load_npz(data_dir / "X_val.npz")
y_val = np.load(data_dir / "y_val.npy")

feature_names = np.load(data_dir / "feature_names.npy")

print("X_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)



# ==================================================
# 2. Model Initialization
# ==================================================

print("\n=== 2. Model Initialization ===")

# Initialize the weighted random forest classifier
rf_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    random_state=42,
    n_jobs=8,
    verbose=1,
    class_weight="balanced"
)



# ==================================================
# 3. Model Training
# ==================================================

print("\n=== 3. Model Training ===")

# Define the model path
model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "weighted_rf.joblib"

# Load or train the model
if model_path.exists():
    rf_model = joblib.load(model_path)
    print("Weighted model loaded successfully.")

else:
    start_time = time.perf_counter()

    rf_model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print("Model training completed.")
    print(f"Training time: {training_time:.2f} seconds")

    joblib.dump(rf_model, model_path)
    print("Weighted model saved successfully.")



# ==================================================
# 4. Default Threshold Evaluation
# ==================================================

print("\n=== 4. Default Threshold Evaluation ===")

# Predict labels and probabilities
y_val_pred = rf_model.predict(X_val)
y_val_prob = rf_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
cm = confusion_matrix(y_val, y_val_pred)
accuracy = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred, zero_division=0)
recall = recall_score(y_val, y_val_pred)
f1 = f1_score(y_val, y_val_pred)
roc_auc = roc_auc_score(y_val, y_val_prob)
ap = average_precision_score(y_val, y_val_prob)

# Display evaluation results
print("Confusion Matrix:")
print(cm)

print(f"Accuracy: {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall: {recall:.6f}")
print(f"F1-score: {f1:.6f}")
print(f"ROC-AUC: {roc_auc:.6f}")
print(f"Average Precision: {ap:.6f}")



# ==================================================
# 5. Optimal Threshold Selection
# ==================================================

print("\n=== 5. Optimal Threshold Selection ===")

# Calculate precision and recall at different thresholds
precisions, recalls, pr_thresholds = precision_recall_curve(
    y_val, y_val_prob
)

# Align arrays with thresholds
precisions = precisions[:-1]
recalls = recalls[:-1]

# Calculate F1-score for each threshold
f1_scores = np.divide(
    2 * precisions * recalls,
    precisions + recalls,
    out=np.zeros_like(precisions),
    where=(precisions + recalls) != 0
)

# Find the optimal threshold
best_index = np.argmax(f1_scores)
best_threshold = pr_thresholds[best_index]

print(f"Optimal threshold: {best_threshold:.8f}")



# ==================================================
# 6. Optimized Model Evaluation
# ==================================================

print("\n=== 6. Optimized Model Evaluation ===")

# Predict labels using the optimal threshold
y_val_optimized = (y_val_prob >= best_threshold).astype(int)

# Calculate optimized evaluation metrics
optimized_cm = confusion_matrix(y_val, y_val_optimized)
optimized_accuracy = accuracy_score(y_val, y_val_optimized)
optimized_precision = precision_score(
    y_val, y_val_optimized, zero_division=0
)
optimized_recall = recall_score(y_val, y_val_optimized)
optimized_f1 = f1_score(y_val, y_val_optimized)

# Display optimized evaluation results
print("Confusion Matrix:")
print(optimized_cm)

print(f"Accuracy: {optimized_accuracy:.6f}")
print(f"Precision: {optimized_precision:.6f}")
print(f"Recall: {optimized_recall:.6f}")
print(f"F1-score: {optimized_f1:.6f}")
print(f"ROC-AUC: {roc_auc:.6f}")
print(f"Average Precision: {ap:.6f}")



# ==================================================
# 7. Result Saving
# ==================================================

print("\n=== 7. Result Saving ===")

# Create a summary of both experiments
results = pd.DataFrame({
    "Model": [
        "Weighted Random Forest",
        "Weighted + Threshold Random Forest"
    ],
    "Threshold": [0.5, best_threshold],
    "Accuracy": [accuracy, optimized_accuracy],
    "Precision": [precision, optimized_precision],
    "Recall": [recall, optimized_recall],
    "F1-score": [f1, optimized_f1],
    "ROC-AUC": [roc_auc, roc_auc],
    "Average Precision": [ap, ap]
})

# Save evaluation results
results.to_csv("result/weighted_metrics.csv", index=False)

print("Weighted model evaluation results saved successfully.")