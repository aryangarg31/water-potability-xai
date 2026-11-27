import io
import os
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from fpdf import FPDF

app = Flask(__name__)

# Load trained artifacts
MODELS_DIR = "models"
PLOTS_DIR = "plots"

model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
imputer = joblib.load(os.path.join(MODELS_DIR, "imputer.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))

with open(os.path.join(MODELS_DIR, "metadata.json"), "r") as f:
    metadata = json.load(f)

FEATURE_NAMES = metadata["feature_names"]
explainer = shap.TreeExplainer(model)

# Reference drinking-water guidelines (WHO / BIS IS 10500)
WHO_LIMITS = {
    "ph": {"min": 6.5, "max": 8.5, "unit": "pH", "label": "pH Level"},
    "Hardness": {"min": 0.0, "max": 300.0, "unit": "mg/L", "label": "Hardness"},
    "Solids": {"min": 0.0, "max": 1000.0, "unit": "ppm", "label": "Total Dissolved Solids"},
    "Chloramines": {"min": 0.0, "max": 4.0, "unit": "ppm", "label": "Chloramines"},
    "Sulfate": {"min": 0.0, "max": 250.0, "unit": "mg/L", "label": "Sulfate"},
    "Conductivity": {"min": 0.0, "max": 400.0, "unit": "uS/cm", "label": "Conductivity"},
    "Organic_carbon": {"min": 0.0, "max": 10.0, "unit": "ppm", "label": "Organic Carbon"},
    "Trihalomethanes": {"min": 0.0, "max": 80.0, "unit": "ug/L", "label": "Trihalomethanes"},
    "Turbidity": {"min": 0.0, "max": 5.0, "unit": "NTU", "label": "Turbidity"},
}


def extract_single_shap(shap_vals):
    """Extract 1D SHAP array for positive class (Potable = 1)."""
    if isinstance(shap_vals, list):
        return np.array(shap_vals[1])[0]
    arr = np.array(shap_vals)
    if arr.ndim == 3:
        return arr[0, :, 1]
    if arr.ndim == 2:
        return arr[0]
    return arr


def evaluate_who_compliance(values_dict):
    """Check each parameter against WHO/BIS safe limits."""
    compliance = []
    violations = 0
    for feat in FEATURE_NAMES:
        val = float(values_dict[feat])
        spec = WHO_LIMITS[feat]
        is_safe = spec["min"] <= val <= spec["max"]
        if not is_safe:
            violations += 1
        status = "Safe" if is_safe else ("Low" if val < spec["min"] else "High")
        compliance.append({
            "feature": feat,
            "label": spec["label"],
            "value": round(val, 2),
            "unit": spec["unit"],
            "safe_range": f"{spec['min']} - {spec['max']} {spec['unit']}",
            "status": status,
        })
    return compliance, violations


def run_prediction(values_dict):
    """Preprocess input, predict potability, and compute SHAP contributions."""
    raw_df = pd.DataFrame([[float(values_dict[f]) for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    imp_arr = imputer.transform(raw_df)
    scaled_arr = scaler.transform(imp_arr)

    pred = int(model.predict(scaled_arr)[0])
    probs = model.predict_proba(scaled_arr)[0]
    potable_prob = float(probs[1])
    confidence = float(probs[pred])

    raw_shap = explainer.shap_values(scaled_arr)
    shap_row = extract_single_shap(raw_shap)

    shap_breakdown = []
    for feat, s_val in zip(FEATURE_NAMES, shap_row):
        shap_breakdown.append({
            "feature": feat,
            "label": WHO_LIMITS[feat]["label"],
            "impact": round(float(s_val), 4),
            "direction": "Increases Safety" if s_val >= 0 else "Decreases Safety",
        })
    shap_breakdown.sort(key=lambda x: abs(x["impact"]), reverse=True)

    compliance, violations = evaluate_who_compliance(values_dict)

    return {
        "potable": bool(pred == 1),
        "verdict": "POTABLE (Safe to Drink)" if pred == 1 else "NON-POTABLE (Unsafe)",
        "potable_probability": round(potable_prob * 100, 2),
        "confidence": round(confidence * 100, 2),
        "model_used": metadata["best_model_name"],
        "violations_count": violations,
        "compliance": compliance,
        "shap_explanation": shap_breakdown,
    }


@app.route("/")
def welcome():
    best_row = next(
        (r for r in metadata["benchmarks"] if r["Model"] == metadata["best_model_name"]),
        metadata["benchmarks"][0],
    )
    return render_template(
        "welcome.html",
        metadata=metadata,
        best_row=best_row,
        who_limits=WHO_LIMITS,
        feature_names=FEATURE_NAMES,
    )


@app.route("/dashboard")
def dashboard():
    plot_files = sorted([f for f in os.listdir(PLOTS_DIR) if f.endswith(".png")])
    return render_template(
        "index.html",
        metadata=metadata,
        who_limits=WHO_LIMITS,
        feature_names=FEATURE_NAMES,
        plot_files=plot_files,
    )


@app.route("/plots/<path:filename>")
def serve_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        payload = request.get_json(force=True)
        for feat in FEATURE_NAMES:
            if feat not in payload or payload[feat] == "":
                return jsonify({"error": f"Missing value for {feat}"}), 400
        result = run_prediction(payload)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/batch", methods=["POST"])
def api_batch():
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded."}), 400
    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv file."}), 400

    try:
        df = pd.read_csv(file)
        missing_cols = [c for c in FEATURE_NAMES if c not in df.columns]
        if missing_cols:
            return jsonify({"error": f"CSV is missing columns: {', '.join(missing_cols)}"}), 400

        X_batch = df[FEATURE_NAMES]
        X_imp = imputer.transform(X_batch)
        X_scaled = scaler.transform(X_imp)

        preds = model.predict(X_scaled)
        probs = model.predict_proba(X_scaled)[:, 1]

        rows = []
        for idx in range(min(len(df), 100)):  # Return first 100 rows for UI preview
            rows.append({
                "sample_id": idx + 1,
                "ph": round(float(X_imp[idx, 0]), 2),
                "Solids": round(float(X_imp[idx, 2]), 1),
                "Turbidity": round(float(X_imp[idx, 8]), 2),
                "potable": bool(preds[idx] == 1),
                "verdict": "Potable" if preds[idx] == 1 else "Non-Potable",
                "probability": round(float(probs[idx]) * 100, 2),
            })

        total = len(preds)
        potable_count = int(np.sum(preds == 1))
        return jsonify({
            "total_samples": total,
            "potable_count": potable_count,
            "non_potable_count": total - potable_count,
            "potable_rate": round((potable_count / total) * 100, 2) if total else 0,
            "preview_rows": rows,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/report", methods=["POST"])
def api_report():
    try:
        payload = request.get_json(force=True)
        result = run_prediction(payload)

        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Header
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Water Potability & XAI Assessment Report", ln=True, align="C")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(
            0, 6,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Model: {result['model_used']}",
            ln=True, align="C",
        )
        pdf.ln(6)

        # Verdict Box
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 9, f"Prediction Verdict: {result['verdict']}", ln=True)
        pdf.set_font("Helvetica", "", 11)
        pdf.cell(
            0, 7,
            f"Potability Probability: {result['potable_probability']}% | Confidence: {result['confidence']}% | WHO Violations: {result['violations_count']}",
            ln=True,
        )
        pdf.ln(5)

        # Parameter Compliance Table
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(55, 8, "Parameter", border=1)
        pdf.cell(35, 8, "Measured", border=1)
        pdf.cell(55, 8, "WHO / BIS Range", border=1)
        pdf.cell(40, 8, "Status", border=1, ln=True)

        pdf.set_font("Helvetica", "", 10)
        for item in result["compliance"]:
            pdf.cell(55, 7, item["label"], border=1)
            pdf.cell(35, 7, f"{item['value']} {item['unit']}", border=1)
            pdf.cell(55, 7, item["safe_range"], border=1)
            pdf.cell(40, 7, item["status"], border=1, ln=True)

        pdf.ln(6)

        # Top SHAP Explainability Drivers
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Top Explainable AI (SHAP) Feature Contributions", ln=True)
        pdf.set_font("Helvetica", "", 10)
        for s in result["shap_explanation"][:5]:
            sign = "+" if s["impact"] >= 0 else ""
            pdf.cell(
                0, 6,
                f"- {s['label']}: {sign}{s['impact']} ({s['direction']})",
                ln=True,
            )

        pdf_bytes = io.BytesIO(bytes(pdf.output()))
        pdf_bytes.seek(0)
        return send_file(
            pdf_bytes,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="water_potability_report.pdf",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)