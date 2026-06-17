# Credit Card Fraud Detection Pipeline

An end-to-end Machine Learning pipeline to identify fraudulent credit card transactions, explicitly engineered to handle extreme class imbalance safely without data leakage.

---

## Objectives
* **Handle Class Imbalance:** Safely apply **SMOTE** (Synthetic Minority Over-sampling Technique) inside cross-validation folds using `imblearn.pipeline.Pipeline`.
* **Model Benchmarking:** Train and tune **Logistic Regression** (linear boundary) against **Random Forest** (ensemble tree split boundary).
* **Target Optimization:** Maximize **Recall**, **Precision**, and **F1-Score** to reliably capture fraud while limiting false positives.

---

## Dataset Distribution
The analysis is performed on **28,924 transactions** with features `V1`–`V28` (PCA components), `Time`, and `Amount`.

* **Legitimate (`Class 0`):** 28,432 samples (~98.3%)
* **Fraudulent (`Class 1`):** 492 samples (~1.7%)

---

##  Pipeline Architecture
Data preprocessing and oversampling are strictly isolated inside individual cross-validation steps to prevent data leakage from the training folds into validation folds:
1. **Logistic Regression Pipeline:** `StandardScaler` ➔ `SMOTE` oversampling ➔ `LogisticRegression(class_weight='balanced')`.
2. **Random Forest Pipeline:** `SMOTE` oversampling ➔ `RandomForestClassifier(class_weight='balanced')`.

### Hyperparameter Tuning
Both pipelines utilize `GridSearchCV` driven by a **Stratified 5-Fold Cross-Validation** strategy optimized for **Recall** to minimize missed fraud cases (False Negatives).

---

## Getting Started

### Installation
Ensure your local environment has the necessary packages installed to avoid missing module errors:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn imbalanced-learn
