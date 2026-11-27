# AquaXAI: Explainable Ensemble Machine Learning Framework for Water Potability Assessment

**UN Sustainable Development Goal:** SDG 6 — Clean Water and Sanitation (Targets 6.1 & 6.3)

## Overview
AquaXAI is a full-stack machine learning web application that predicts drinking water potability from nine physicochemical parameters (`pH`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, and `Turbidity`). Beyond binary classification, it integrates **TreeSHAP** for real-time per-sample explainability and audits each measurement against **WHO / BIS IS 10500** drinking-water limits.

## Key Features
- **Multi-Model Benchmarking:** Compares 5 classifiers (Logistic Regression, SVM, Random Forest, XGBoost, LightGBM) with KNN Imputation, Standard Scaling, and SMOTE class balancing.
- **Live Explainable AI (SHAP):** Displays exact feature attributions explaining *why* a water sample was classified as Potable or Non-Potable.
- **WHO / BIS Compliance Audit:** Highlights individual parameter violations alongside safe ranges.
- **Batch CSV Lab Testing:** Evaluates bulk lab datasets in seconds with summary KPIs.
- **PDF Assessment Reports:** Exports downloadable diagnostic reports via `fpdf2`.

## Benchmark Results (Test Set)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Deployed)** | **62.96%** | **0.5277** | **0.4844** | **0.5051** | **0.6601** |
| XGBoost | 63.41% | 0.5328 | 0.5078 | 0.5200 | 0.6561 |
| SVM (RBF) | 60.21% | 0.4910 | 0.5312 | 0.5103 | 0.6449 |
| LightGBM | 60.52% | 0.4939 | 0.4727 | 0.4830 | 0.6414 |
| Logistic Regression | 51.98% | 0.4119 | 0.5391 | 0.4670 | 0.5446 |

## Setup & Usage
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_benchmark.py
python app.py