import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Prevent GUI blocking on Windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# Paths
DATA_PATH = os.path.join("data", "water_potability.csv")
MODELS_DIR = "models"
PLOTS_DIR = "plots"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def extract_positive_shap(shap_values):
    """Normalize SHAP output across RF, XGBoost, and LightGBM versions."""
    if isinstance(shap_values, list):
        return np.array(shap_values[1])
    arr = np.array(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def generate_eda_plots(df):
    print("[1/5] Generating EDA plots...")

    # 1. Missing values chart
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        plt.figure(figsize=(7, 4))
        sns.barplot(x=missing.index, y=missing.values, palette="viridis")
        plt.title("Missing Values per Feature (Raw Dataset)")
        plt.ylabel("Missing Count")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "eda_missing_values.png"), dpi=300)
        plt.close()

    # 2. Class distribution chart
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="Potability", data=df, palette=["#e74c3c", "#2ecc71"])
    ax.set_xticklabels(["Non-Potable (0)", "Potable (1)"])
    plt.title("Target Class Distribution (Before SMOTE)")
    plt.ylabel("Sample Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "eda_class_distribution.png"), dpi=300)
    plt.close()

    # 3. Correlation heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, linewidths=0.5)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "eda_correlation_heatmap.png"), dpi=300)
    plt.close()


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please verify data/water_potability.csv exists.")

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    generate_eda_plots(df)

    # Split features and target
    feature_names = [col for col in df.columns if col != "Potability"]
    X = df[feature_names]
    y = df["Potability"]

    # Stratified train-test split BEFORE preprocessing to prevent data leakage
    print("[2/5] Preprocessing (KNN Imputation -> Standard Scaling -> SMOTE)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    imputer = KNNImputer(n_neighbors=5)
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # Apply SMOTE strictly on training data
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"Training set after SMOTE: {X_train_res.shape[0]} balanced samples.")

    # Candidate models (2 baselines + 3 ensembles)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", C=1.5, probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=16, min_samples_split=4, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss"
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
        ),
    }

    ensemble_names = {"Random Forest", "XGBoost", "LightGBM"}
    results = []
    roc_data = {}
    trained_models = {}

    print("[3/5] Training & benchmarking 5 models...")
    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
        })

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        trained_models[name] = (model, y_pred)

    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    results_df.to_csv(os.path.join(PLOTS_DIR, "model_comparison.csv"), index=False)

    print("\n================ MODEL BENCHMARK RESULTS ================")
    print(results_df.to_string(index=False))
    print("=========================================================\n")

    # Select best Ensemble model (for fast, exact TreeSHAP explainability in Flask)
    ensemble_df = results_df[results_df["Model"].isin(ensemble_names)]
    best_model_name = ensemble_df.iloc[0]["Model"]
    best_model, best_preds = trained_models[best_model_name]
    print(f"Selected Best Ensemble Model for Deployment & XAI: {best_model_name}")

    # Plot 1: ROC Curves for all models
    print("[4/5] Saving benchmark charts & confusion matrix...")
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison Across Models")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curves.png"), dpi=300)
    plt.close()

    # Plot 2: Model Comparison Bar Chart
    melted = results_df.melt(id_vars="Model", value_vars=["Accuracy", "F1-Score", "ROC-AUC"],
                             var_name="Metric", value_name="Score")
    plt.figure(figsize=(10, 5))
    sns.barplot(x="Model", y="Score", hue="Metric", data=melted, palette="Set2")
    plt.ylim(0, 1.0)
    plt.title("Model Performance Comparison")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"), dpi=300)
    plt.close()

    # Plot 3: Confusion Matrix for Best Ensemble Model
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-Potable", "Potable"],
                yticklabels=["Non-Potable", "Potable"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix_best.png"), dpi=300)
    plt.close()

    # Plot 4: Global SHAP Summary Plot (for Research Paper)
    print("[5/5] Computing SHAP explainability values & saving artifacts...")
    explainer = shap.TreeExplainer(best_model)
    X_test_df = pd.DataFrame(X_test_scaled, columns=feature_names)
    raw_shap = explainer.shap_values(X_test_df)
    shap_pos = extract_positive_shap(raw_shap)

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_pos, X_test_df, show=False)
    plt.title(f"Global Feature Impact (SHAP) — {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "shap_summary.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Save model, preprocessors, and metadata for Flask
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(imputer, os.path.join(MODELS_DIR, "imputer.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    metadata = {
        "best_model_name": best_model_name,
        "feature_names": feature_names,
        "benchmarks": results_df.to_dict(orient="records"),
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nAll models saved to 'models/' and paper-ready charts saved to 'plots/'.")


if __name__ == "__main__":
    main()