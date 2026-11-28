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

## 7. Project Progress

- [x] Dataset Acquisition
- [x] Exploratory Data Analysis
- [x] Data Preprocessing
- [ ] Baseline Random Forest Model
- [ ] Feature Engineering and Model Improvement
- [ ] Gradient Boosting Model
- [ ] Model Evaluation and Comparison

## 8. Future Work

- Currency conversion as a feature engineering method
- Class imbalance handling
- Hyperparameter tuning
- Model performance comparison

## 9. Project Status

In Progress
