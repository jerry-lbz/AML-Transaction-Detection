import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from scipy.sparse import load_npz
from sklearn.metrics import roc_curve, precision_recall_curve

# ==================================================
# 1. Result Loading
# ==================================================

print("\n=== 1. Result Loading ===")

# Load evaluation results
baseline = pd.read_csv("result/baseline_metrics.csv")
threshold = pd.read_csv("result/threshold_metrics.csv")
weighted = pd.read_csv("result/weighted_metrics.csv")

# Add the default threshold to the baseline results
baseline["Threshold"] = 0.5

# Combine all evaluation results
comparison = pd.concat(
    [baseline, threshold, weighted],
    ignore_index=True
)

# Reorder columns
comparison = comparison[
    ["Model", "Threshold", "Accuracy", "Precision",
     "Recall", "F1-score", "ROC-AUC", "Average Precision"]
]

# Display and save the comparison table
print(comparison.to_string(index=False))

comparison.to_csv("result/model_comparison.csv", index=False)



# ==================================================
# 2. Performance Visualization
# ==================================================

print("\n=== 2. Performance Visualization ===")

# Define model labels
model_labels = [
    "Baseline RF",
    "Threshold RF",
    "Weighted RF",
    "Weighted + Threshold"
]

# Define bar positions
x = np.arange(len(model_labels))
width = 0.25

# Plot model performance
plt.figure(figsize=(12, 6))

plt.bar(x - width, comparison["Precision"], width, label="Precision")
plt.bar(x, comparison["Recall"], width, label="Recall")
plt.bar(x + width, comparison["F1-score"], width, label="F1-score")

plt.xticks(x, model_labels)
plt.ylabel("Score")
plt.ylim(0, 1)
plt.title("Random Forest Model Performance Comparison")
plt.legend()
plt.tight_layout()

# Save the comparison figure
plt.savefig("result/model_comparison.png", dpi=300)
plt.close()

print("Model comparison results saved successfully.")



# ==================================================
# 3. ROC and Precision-Recall Curves
# ==================================================

print("\n=== 3. ROC and Precision-Recall Curves ===")

# Load the validation dataset
X_val = load_npz("data/processed/X_val.npz")
y_val = np.load("data/processed/y_val.npy")

# Load the trained models
baseline_model = joblib.load("models/baseline_rf.joblib")
weighted_model = joblib.load("models/weighted_rf.joblib")

# Predict laundering probabilities
baseline_prob = baseline_model.predict_proba(X_val)[:, 1]
weighted_prob = weighted_model.predict_proba(X_val)[:, 1]


# Calculate ROC curves
baseline_fpr, baseline_tpr, _ = roc_curve(y_val, baseline_prob)
weighted_fpr, weighted_tpr, _ = roc_curve(y_val, weighted_prob)

# Plot ROC curves
plt.figure(figsize=(8, 6))

plt.plot(baseline_fpr, baseline_tpr, label="Baseline RF")
plt.plot(weighted_fpr, weighted_tpr, label="Weighted RF")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Validation Set")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("result/roc_comparison.png", dpi=300)
plt.close()

# Calculate precision-recall curves
baseline_precision, baseline_recall, _ = precision_recall_curve(
    y_val, baseline_prob
)

weighted_precision, weighted_recall, _ = precision_recall_curve(
    y_val, weighted_prob
)

# Plot precision-recall curves
plt.figure(figsize=(8, 6))

plt.plot(baseline_recall, baseline_precision, label="Baseline RF")
plt.plot(weighted_recall, weighted_precision, label="Weighted RF")

plt.axhline(
    np.mean(y_val),
    linestyle="--",
    label="Random Reference"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison - Validation Set")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("result/pr_comparison.png", dpi=300)
plt.close()

print("ROC and Precision-Recall curves saved successfully.")