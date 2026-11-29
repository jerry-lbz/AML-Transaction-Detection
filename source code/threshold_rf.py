import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score
)

# ==================================================
# 1. Data Loading
# ==================================================

print("\n=== 1. Data Loading ===")

# Define the data directory
data_dir = Path("data/processed")

# Load the validation set
X_val = load_npz(data_dir / "X_val.npz")
y_val = np.load(data_dir / "y_val.npy")

# Check the loaded data
print("X_val shape:", X_val.shape)
print("y_val shape:", y_val.shape)



# ==================================================
# 2. Model Loading
# ==================================================

print("\n=== 2. Model Loading ===")

# Define the saved model path
model_path = Path("models/baseline_rf.joblib")

# Load the trained random forest model
rf_model = joblib.load(model_path)

print("Baseline model loaded successfully.")



# ==================================================
# 3. Probability Prediction
# ==================================================

print("\n=== 3. Probability Prediction ===")

# Predict laundering probabilities
y_val_prob = rf_model.predict_proba(X_val)[:, 1]

# Check the probability distribution
print("Probability shape:", y_val_prob.shape)
print(f"Minimum probability: {np.min(y_val_prob):.6f}")
print(f"Maximum probability: {np.max(y_val_prob):.6f}")
print(f"Mean probability: {np.mean(y_val_prob):.6f}")



# ==================================================
# 4. Threshold Evaluation
# ==================================================

print("\n=== 4. Threshold Evaluation ===")

# Define classification thresholds
thresholds = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01, 0.005, 0.001]

# Evaluate different classification thresholds
for threshold in thresholds:

    # Convert predicted probabilities into class labels
    y_pred = (y_val_prob >= threshold).astype(int)

    # Calculate evaluation metrics
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)

    # Display the evaluation results
    print(f"Threshold: {threshold:.3f} | "
          f"Precision: {precision:.6f} | "
          f"Recall: {recall:.6f} | "
          f"F1-score: {f1:.6f}")



# ==================================================
# 5. Optimal Threshold Selection
# ==================================================

print("\n=== 5. Optimal Threshold Selection ===")

# Calculate precision and recall at different thresholds
precisions, recalls, pr_thresholds = precision_recall_curve(
y_val, y_val_prob
)

# Check the array shapes
print("Precision shape:", precisions.shape)
print("Recall shape:", recalls.shape)
print("Threshold shape:", pr_thresholds.shape)

# Align precision and recall with thresholds
precisions = precisions[:-1]
recalls = recalls[:-1]

# Calculate F1-score for each threshold
f1_scores = np.divide(
    2 * precisions * recalls,
    precisions + recalls,
    out=np.zeros_like(precisions),
    where=(precisions + recalls) != 0
)

# Find the index of the highest F1-score
best_index = np.argmax(f1_scores)

# Extract the optimal threshold and corresponding metrics
best_threshold = pr_thresholds[best_index]
best_precision = precisions[best_index]
best_recall = recalls[best_index]
best_f1 = f1_scores[best_index]

# Display the optimal threshold results
print(f"Optimal threshold: {best_threshold:.8f}")
print(f"Precision: {best_precision:.6f}")
print(f"Recall: {best_recall:.6f}")
print(f"F1-score: {best_f1:.6f}")



# ==================================================
# 6. Optimized Model Evaluation
# ==================================================

print("\n=== 6. Optimized Model Evaluation ===")

# Predict labels using the optimal threshold
y_val_pred = (y_val_prob >= best_threshold).astype(int)

# Calculate evaluation metrics
cm = confusion_matrix(y_val, y_val_pred)
accuracy = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred, zero_division=0)
recall = recall_score(y_val, y_val_pred)
f1 = f1_score(y_val, y_val_pred)

# Display evaluation results
print("Confusion Matrix:")
print(cm)

print(f"Accuracy: {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall: {recall:.6f}")
print(f"F1-score: {f1:.6f}")



# ==================================================
# 7. Visualization and Result Saving
# ==================================================

print("\n=== 7. Visualization and Result Saving ===")

# Plot threshold performance
plt.figure(figsize=(10, 6))

plt.plot(pr_thresholds, precisions, label="Precision")
plt.plot(pr_thresholds, recalls, label="Recall")
plt.plot(pr_thresholds, f1_scores, label="F1-score")

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Optimal Threshold: {best_threshold:.4f}"
)

plt.xscale("log")
plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Random Forest Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("result/threshold_optimization.png", dpi=300)
plt.close()

# Save evaluation results
results = pd.DataFrame({
    "Model": ["Threshold Optimized Random Forest"],
    "Threshold": [best_threshold],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1-score": [f1],
    "ROC-AUC": [roc_auc_score(y_val, y_val_prob)],
    "Average Precision": [average_precision_score(y_val, y_val_prob)]
})

results.to_csv("result/threshold_metrics.csv", index=False)

print("Threshold optimization results saved successfully.")