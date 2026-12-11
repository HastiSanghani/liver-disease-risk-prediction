Near-Duplicate Leakage and Explanation Agreement in Liver Disease Risk Prediction

Project Overview

This repository contains the implementation of our research on machine learning-based liver disease risk prediction, near-duplicate data leakage, and explainable artificial intelligence (XAI).

The study investigates how repeated and near-duplicate laboratory profiles can influence model evaluation and examines the agreement between SHAP and LIME explanations under leakage-aware evaluation.

Research Objectives

- Investigate exact and near-duplicate laboratory profiles in liver disease datasets.
- Compare conventional validation with group-based validation.
- Evaluate multiple machine learning classifiers.
- Examine external validation using the UCI Indian Liver Patient Dataset (ILPD).
- Analyse model explanations using SHAP and LIME.
- Evaluate explanation agreement and stability.
- Provide an interactive Streamlit dashboard for exploring predictions and explanations.

Datasets

Kaggle Liver Patient Dataset (LPD)
- Records: 30,691
- Features: 10 clinical and demographic predictors.
- Target: Liver disease / No liver disease.

UCI Indian Liver Patient Dataset (ILPD)
- Original records: 583
- Exact-deduplicated records used in the reported analysis: 570.

Dataset sources:
- Kaggle: Liver Patient Dataset (LPD)
- UCI Machine Learning Repository: Indian Liver Patient Dataset

Please refer to the original dataset sources and licences before downloading or redistributing the data.

Machine Learning Models

The research evaluates:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- Multilayer Perceptron (MLP)

Methodology

The research includes:

1. Data preprocessing and missing-value handling.
2. Exact and near-duplicate profile analysis.
3. Conventional and group-based validation.
4. Model training and performance evaluation.
5. External validation using ILPD.
6. SHAP-based feature attribution.
7. LIME-based local explanations.
8. SHAP–LIME agreement and stability analysis.

Explainable AI

The project uses:

- SHAP for feature attribution.
- LIME for local interpretable explanations.

The explanations are compared across leakage-aware and leakage-prone model settings.

liver-disease-risk-prediction/
├── README.md
├── .gitignore
