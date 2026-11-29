# Anti-Money Laundering Detection Using Machine Learning

## 1. Project Overview

This project explores the application of machine learning to anti-money laundering (AML) detection using synthetic financial transaction data.

The objective is to identify potentially suspicious transactions and evaluate the effectiveness of different machine learning methods.

## 2. Dataset

The dataset used in this project is the IBM HI-Small AML dataset.

- Total transactions: 5,078,345
- Normal transactions: 5,073,168
- Laundering transactions: 5,177
- Laundering rate: 0.101943%
- Payment currencies: 15
- Payment formats: 7
- Original features and target: 11 columns

Dataset source: [IBM Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)

## 3. Tools and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SciPy
- Joblib
- Git and GitHub

## 4. Exploratory Data Analysis

The EDA focuses on data quality, class imbalance, transaction amounts, payment formats, and transaction time.

### Class Distribution

![Class Distribution](result/class_distribution.png)

### Transaction Amount Distribution

![Transaction Amount Distribution](result/amount_distribution.png)

### Laundering Rate by Payment Format

![Payment Format Analysis](result/payment_format_rates.png)

### Laundering Rate by Hour

![Temporal Analysis](result/hourly_rates.png)

## 5. Key Findings

- No missing values were detected.
- Nine duplicate rows were identified.
- The dataset exhibits extreme class imbalance.
- Laundering transactions have higher median payment amounts across all 15 payment currencies.
- ACH has the highest observed laundering rate among payment formats.
- Laundering rates vary throughout the day.

These findings describe the synthetic dataset and should not be directly generalized to real-world financial transactions.

## 6. Data Preprocessing

The data preprocessing pipeline includes the following steps:

- Data cleaning: removal of 9 duplicate transactions.
- Feature selection: exclusion of bank and account identifiers.
- Feature extraction: extraction of the transaction hour from timestamps.
- Dataset splitting: chronological splitting with an approximate 70/15/15 ratio.
- Categorical encoding: one-hot encoding fitted only on the training set.
- Data saving: storage of processed features, target labels, feature names, and the fitted encoder.

### Processed Dataset

| Dataset | Transactions | Normal | Laundering |
|---|---:|---:|---:|
| Training | 3,554,647 | 3,551,791 | 2,856 |
| Validation | 761,590 | 760,830 | 760 |
| Test | 762,099 | 760,538 | 1,561 |
| Total | 5,078,336 | 5,073,159 | 5,177 |

The final model input consists of 40 features:

- 3 numerical features
- 15 receiving currency features
- 15 payment currency features
- 7 payment format features

Sparse matrices are used to reduce memory and storage requirements.

### Usage

1. Download the HI-Small transaction dataset from the dataset source.
2. Place `HI-Small_Trans.csv` in the `data/` directory.
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the preprocessing script from the project root:

   ```bash
   python "source code/preprocessing_v2.py"
   ```

The processed data will be saved in `data/processed/`.

The raw and processed datasets are excluded from the GitHub repository.

## 7. Baseline Random Forest

A Random Forest classifier was trained as the baseline model for anti-money laundering detection.

### Model Configuration

| Hyperparameter | Value |
|---|---:|
| Number of Estimators | 50 |
| Maximum Depth | 15 |
| Random State | 42 |
| Parallel Workers | 8 |
| Class Weight | None |
| Classification Threshold | 0.5 |

### Validation Results

| Metric | Value |
|---|---:|
| Accuracy | 0.999002 |
| Precision | 0.000000 |
| Recall | 0.000000 |
| F1-score | 0.000000 |
| ROC-AUC | 0.908897 |
| Average Precision | 0.046773 |
| Training Time | 67.46 seconds |

### Confusion Matrix

| Actual / Predicted | Normal | Laundering |
|---|---:|---:|
| Normal | 760,830 | 0 |
| Laundering | 760 | 0 |

### Feature Importance

![Baseline Feature Importance](result/baseline_feature_importance.png)

### Key Findings

- The baseline model achieved high accuracy but failed to identify laundering transactions at the default classification threshold.
- The ROC-AUC of 0.908897 indicates good ranking ability.
- The Average Precision is approximately 46.9 times the random-ranking reference level.
- Amount Paid and Amount Received account for approximately 77.31% of total feature importance.
- The four most important features account for approximately 95.09% of total feature importance.
- Class imbalance handling and threshold adjustment will be investigated to improve detection performance.
- Impurity-based feature importance does not establish causal relationships.

### Usage

Run the baseline model after completing data preprocessing:

```bash
python "source code/baseline_rf.py"
```

The trained model is saved locally in `models/baseline_rf.joblib` and automatically loaded in subsequent runs.

If the training data or model hyperparameters are changed, the saved model must be replaced or removed before retraining.

### Output Files

- `result/baseline_metrics.csv`
- `result/baseline_feature_importance.png`
- `models/baseline_rf.joblib`

The trained model files are excluded from the GitHub repository.

## 8. Model Improvement

Two optimization strategies were investigated to address the extreme class imbalance:

- Classification threshold optimization
- Class weighting

Four experimental configurations were evaluated using the same Random Forest architecture.

| Model | Class Weight | Threshold |
|---|---|---:|
| Baseline RF | None | 0.5 |
| Threshold RF | None | 0.032536 |
| Weighted RF | balanced | 0.5 |
| Weighted + Threshold RF | balanced | 0.961931 |

The optimized thresholds were selected by maximizing the F1-score on the validation set.

### Threshold Optimization

![Threshold Optimization](result/threshold_optimization.png)

### Validation Results

| Model | Precision | Recall | F1-score | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|
| Baseline RF | 0 | 0 | 0 | 0.908897 | 0.046773 |
| Threshold RF | 0.096076 | 0.186842 | 0.126899 | 0.908897 | 0.046773 |
| Weighted RF | 0.012003 | 0.819737 | 0.023659 | 0.910896 | 0.049819 |
| Weighted + Threshold RF | 0.137255 | 0.128947 | 0.132972 | 0.910896 | 0.049819 |

### Model Comparison

![Model Comparison](result/model_comparison.png)

### ROC Curve

![ROC Curve](result/roc_comparison.png)

### Precision-Recall Curve

![Precision-Recall Curve](result/pr_comparison.png)

The Weighted + Threshold Random Forest was selected as the final model based on the highest validation F1-score.

## 9. Final Test Set Evaluation

All four experimental configurations were evaluated on an independent chronological test set without further model or threshold tuning.

The test set contains 762,099 transactions, including 1,561 laundering transactions.

### Test Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Baseline RF | 0.997952 | 0 | 0 | 0 | 0.946916 | 0.117346 |
| Threshold RF | 0.996226 | 0.180670 | 0.238309 | 0.205525 | 0.946916 | 0.117346 |
| Weighted RF | 0.917582 | 0.021918 | 0.899423 | 0.042792 | 0.945873 | 0.115335 |
| Weighted + Threshold RF | 0.997289 | 0.252693 | 0.165279 | 0.199845 | 0.945873 | 0.115335 |

### Detection Results

| Model | True Positives | False Positives | False Negatives |
|---|---:|---:|---:|
| Baseline RF | 0 | 0 | 1,561 |
| Threshold RF | 372 | 1,687 | 1,189 |
| Weighted RF | 1,404 | 62,654 | 157 |
| Weighted + Threshold RF | 258 | 763 | 1,303 |

### Test Performance Comparison

![Final Test Comparison](result/final_test_comparison.png)

Although Threshold RF achieved the highest test F1-score, the final selected model remains Weighted + Threshold RF because model selection was performed exclusively on the validation set.

## 10. Research Conclusions

### Experimental Findings

- High accuracy does not necessarily indicate effective detection in highly imbalanced datasets.
- Threshold optimization improves classification performance without model retraining.
- Class weighting significantly improves recall but introduces substantial false positives.
- Combining class weighting with threshold optimization improves precision and reduces false alarms compared with class weighting alone.

### Model Selection

- Final selected model: Weighted + Threshold Random Forest, based on validation F1-score.
- Highest test F1-score: Threshold Random Forest.
- Highest test recall: Weighted Random Forest.
- Highest test precision: Weighted + Threshold Random Forest.

### Practical Implications

From a banking risk-management perspective, missing laundering transactions may have more serious consequences than investigating false alarms.

The Weighted Random Forest detected 89.94% of laundering transactions on the test set. Therefore, it may be preferable for initial risk screening when minimizing missed detections is the primary objective and sufficient investigation resources are available.

However, model selection should consider investigation costs, operational constraints, and the consequences of false positives and false negatives.

### Limitations

- The experiments use synthetic financial transaction data.
- The model relies primarily on individual transaction features.
- Customer behavior and transaction network relationships are not incorporated.
- Real-world investigation costs and operational constraints are not evaluated.
- None of the four configurations demonstrates sufficient evidence for standalone real-world AML deployment.

Machine learning should be considered a potential supplementary risk-screening tool rather than a replacement for existing AML systems.

## 11. Reproduction

After downloading the dataset and installing the dependencies, run the following scripts from the project root in order:

```bash
python "source code/preprocessing_v2.py"
python "source code/baseline_rf.py"
python "source code/threshold_rf.py"
python "source code/weighted_rf.py"
python "source code/model_comparison.py"
python "source code/final_evaluation.py"
```

Trained models are stored locally in `models/`.

Evaluation results and visualization figures are stored in `result/`.

Raw datasets, processed datasets, and trained models are excluded from the GitHub repository.

## 12. Project Progress

- [x] Dataset Acquisition
- [x] Exploratory Data Analysis
- [x] Data Preprocessing
- [x] Baseline Random Forest Model
- [x] Threshold Optimization
- [x] Class Weight Optimization
- [x] Combined Optimization
- [x] Model Evaluation and Comparison
- [x] Independent Test Set Evaluation
- [ ] Final Presentation

## 13. Future Work

- Gradient Boosting model comparison
- Currency conversion and additional feature engineering
- Hyperparameter tuning
- Customer behavioral analysis
- Transaction network analysis
- Cost-sensitive model evaluation
- Validation using real-world financial data

## 14. Project Status

Core implementation and experimental evaluation completed.

Final presentation in preparation.