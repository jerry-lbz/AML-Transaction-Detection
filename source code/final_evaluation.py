import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ==================================================
# 1. Data Loading
# ==================================================

print("\n=== 1. Data Loading ===")

# Load the independent test set
X_test = load_npz("data/processed/X_test.npz")
y_test = np.load("data/processed/y_test.npy")

# Check the test dataset
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
print("Normal transactions:", np.sum(y_test == 0))
print("Laundering transactions:", np.sum(y_test == 1))



# ==================================================
# 2. Model Loading and Prediction
# ==================================================

print("\n=== 2. Model Loading and Prediction ===")

# Load trained models
baseline_model = joblib.load("models/baseline_rf.joblib")
weighted_model = joblib.load("models/weighted_rf.joblib")

# Load thresholds selected on the validation set
threshold_results = pd.read_csv("result/threshold_metrics.csv")
weighted_results = pd.read_csv("result/weighted_metrics.csv")

baseline_threshold = threshold_results["Threshold"].iloc[0]
weighted_threshold = weighted_results["Threshold"].iloc[1]

# Predict laundering probabilities
baseline_prob = baseline_model.predict_proba(X_test)[:, 1]
weighted_prob = weighted_model.predict_proba(X_test)[:, 1]

print(f"Optimized baseline threshold: {baseline_threshold:.8f}")
print(f"Optimized weighted threshold: {weighted_threshold:.8f}")

print("Test probability prediction completed.")



# ==================================================
# 3. Test Set Evaluation
# ==================================================

print("\n=== 3. Test Set Evaluation ===")

# Define the four experimental configurations
experiments = [
    ("Baseline RF", baseline_prob, 0.5),
    ("Threshold RF", baseline_prob, baseline_threshold),
    ("Weighted RF", weighted_prob, 0.5),
    ("Weighted + Threshold RF", weighted_prob, weighted_threshold)
]

results = []

# Evaluate each configuration
for name, probabilities, threshold in experiments:

    # Generate predicted labels
    if name in ["Baseline RF", "Weighted RF"]:
        y_pred = (probabilities > threshold).astype(int)
    else:
        y_pred = (probabilities >= threshold).astype(int)

    # Calculate the confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Calculate evaluation metrics
    metrics = {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Average Precision": average_precision_score(y_test, probabilities)
    }

    results.append(metrics)

    print(f"\n{name}")
    print("Confusion Matrix:")
    print(cm)

# Convert results into a DataFrame
test_results = pd.DataFrame(results)

print("\nFinal Test Set Results:")
print(test_results.to_string(index=False))



# ==================================================
# 4. Visualization and Result Saving
# ==================================================

print("\n=== 4. Visualization and Result Saving ===")

# Save test evaluation results
test_results.to_csv("result/final_test_results.csv", index=False)

# Define bar positions
x = np.arange(len(test_results))
width = 0.25

# Plot test set performance
plt.figure(figsize=(12, 6))

plt.bar(x - width, test_results["Precision"], width, label="Precision")
plt.bar(x, test_results["Recall"], width, label="Recall")
plt.bar(x + width, test_results["F1-score"], width, label="F1-score")

plt.xticks(x, test_results["Model"])
plt.ylabel("Score")
plt.ylim(0, 1)
plt.title("Random Forest Performance Comparison - Test Set")
plt.legend()
plt.tight_layout()

# Save the comparison figure
plt.savefig("result/final_test_comparison.png", dpi=300)
plt.close()

print("Final test evaluation results saved successfully.")