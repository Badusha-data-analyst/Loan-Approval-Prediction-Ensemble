# Loan Approval Prediction System (Ensemble Learning)

An end-to-end machine learning project that predicts loan eligibility using an **XGBoost Classifier**. This project includes the complete data analysis pipeline and an interactive, responsive **Flask web application** interface.

---

## 📊 Subject Matter & Project Overview

Loan analysis is a critical task for financial institutions to minimize default risk while optimizing approval rates. This project uses historical applicant data to analyze risk factors and accurately predict eligibility based on credit history, income, and asset metrics.

* **Objective:** Build an ensemble learning classification model to determine whether a loan applicant is a default risk or eligible for approval.
* **Core Framework:** Predictive modeling using gradient boosting techniques optimized for handling structured financial tables.
* **Interface:** A clean, colorful, and secure user interface designed for live testing and instant prediction feedback.

---

## 🛠️ Subject Expertise & Pipeline

### 1. Exploratory Data Analysis & Preprocessing
* Checked for structural null values and evaluated descriptive statistical distributions.
* Visualized key risk drivers, focusing heavily on data distributions like **CIBIL Score** distributions.
* Transformed categorical features (`education`, `self_employed`, `loan_status`) using label encoding for model compatibility.
* Stratified data split ($70\%$ training, $30\%$ testing) to preserve minority class ratios.

### 2. Predictive Modeling & Optimization
* Engineered an ensemble learning architecture using the **XGBoost Classifier** algorithm.
* Evaluated performance using accuracy metrics across both training and unseen testing pipelines to ensure high generalization performance.

### 3. Application Engineering
* Serialized the model and preprocessing encoders via binary file pickling.
* Implemented a **Flask back-end app script** running a secure `POST` request environment.
* Built a responsive grid-layout **HTML/CSS frontend** with instant data validation checks.

---

## 📂 Project Directory Structure

```text
Loan-Approval-Prediction-Ensemble/
│
├── Loan Prediction App/             # Deployment & Production App
│   ├── app.py                       # Flask Back-end Router
│   ├── loan_model.pkl               # Saved XGBoost Model File
│   ├── label_encoder.pkl            # Saved Label Encoder File
│   ├── requirements.txt             # App Dependency List
│   └── templates/
│       └── index.html               # Frontend User Interface
│
└── Loan-Approval-Prediction-XGBoost/ # Research & Development Phase
    ├── loan_approval_dataset.csv    # Raw Financial Dataset
    └── loan_prediction_notebook.ipynb # Google Colab Notebook
