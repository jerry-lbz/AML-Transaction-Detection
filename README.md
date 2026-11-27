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
- Matplotlib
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

## 6. Project Progress

- [x] Dataset Acquisition
- [x] Exploratory Data Analysis
- [ ] Data Preprocessing
- [ ] Baseline Random Forest Model
- [ ] Feature Engineering and Model Improvement
- [ ] Gradient Boosting Model
- [ ] Model Evaluation and Comparison

## 7. Future Work

- Currency conversion as a feature engineering method
- Class imbalance handling
- Hyperparameter tuning
- Model performance comparison

## 8. Project Status

In Progress
