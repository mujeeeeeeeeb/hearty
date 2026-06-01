"""
Prediction service – contains all business logic for running inference
and building the structured response from raw model outputs.

IMPORTANT – Class label semantics of this model:
  Class 0  →  Heart Disease  (high risk)
  Class 1  →  No Disease     (low risk)

Risk percentage = predict_proba()[0][0] * 100
"""
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd

from app.schemas import PredictRequest, PredictResponse, Contributor
from app.services.model_loader import get_model

# ---------------------------------------------------------------------------
# Feature importance reference (from training; used for contributor ranking)
# ---------------------------------------------------------------------------
FEATURE_IMPORTANCES: Dict[str, float] = {
    "age":      0.0928,
    "sex":      0.0357,
    "cp":       0.1038,
    "trestbps": 0.0775,
    "chol":     0.0748,
    "fbs":      0.0117,
    "restecg":  0.0198,
    "thalach":  0.1197,
    "exang":    0.0758,
    "oldpeak":  0.1285,
    "slope":    0.0511,
    "ca":       0.1155,
    "thal":     0.0933,
}

FEATURE_ORDER = list(FEATURE_IMPORTANCES.keys())


# ---------------------------------------------------------------------------
# Clinical reference ranges & label mappings
# ---------------------------------------------------------------------------
def _classify_field(field: str, value: float) -> Tuple[str, float]:
    """
    Returns (status_label, normalized_impact_0_1).
    The normalized impact is used by the frontend progress bar.
    """
    if field == "age":
        if value < 40:
            return "Normal", 0.1
        if value < 55:
            return "Moderate", 0.45
        if value < 65:
            return "Elevated", 0.70
        return "High", 0.90

    if field == "trestbps":          # resting blood pressure
        if value < 120:
            return "Normal", 0.1
        if value < 130:
            return "Elevated", 0.45
        if value < 140:
            return "High", 0.70
        return "Very High", 0.90

    if field == "chol":              # cholesterol
        if value < 200:
            return "Normal", 0.1
        if value < 240:
            return "Borderline", 0.50
        return "High", 0.88

    if field == "thalach":           # max heart rate (lower = worse for older)
        if value >= 150:
            return "Normal", 0.1
        if value >= 120:
            return "Reduced", 0.55
        return "Low", 0.85

    if field == "oldpeak":           # ST depression
        if value == 0:
            return "Normal", 0.05
        if value < 1.0:
            return "Mild", 0.35
        if value < 2.0:
            return "Moderate", 0.60
        return "Significant", 0.90

    if field == "ca":                # vessels colored
        impacts = {0: 0.05, 1: 0.40, 2: 0.70, 3: 0.90, 4: 0.95}
        labels  = {0: "Normal", 1: "Mild", 2: "Moderate", 3: "High", 4: "Severe"}
        v = int(value)
        return labels.get(v, "Unknown"), impacts.get(v, 0.5)

    if field == "thal":
        labels  = {0: "Normal", 1: "Fixed Defect", 2: "Normal", 3: "Reversible Defect"}
        impacts = {0: 0.05, 1: 0.75, 2: 0.05, 3: 0.85}
        v = int(value)
        return labels.get(v, "Unknown"), impacts.get(v, 0.5)

    if field == "exang":
        return ("Yes – Risk Factor", 0.80) if value == 1 else ("No", 0.05)

    if field == "fbs":
        return ("Elevated (>120 mg/dl)", 0.65) if value == 1 else ("Normal", 0.05)

    if field == "cp":
        labels  = {0: "Typical Angina", 1: "Atypical Angina",
                   2: "Non-anginal", 3: "Asymptomatic"}
        impacts = {0: 0.85, 1: 0.55, 2: 0.35, 3: 0.10}
        v = int(value)
        return labels.get(v, "Unknown"), impacts.get(v, 0.5)

    if field == "slope":
        labels  = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
        impacts = {0: 0.35, 1: 0.65, 2: 0.85}
        v = int(value)
        return labels.get(v, "Unknown"), impacts.get(v, 0.5)

    if field == "restecg":
        labels  = {0: "Normal", 1: "ST-T Abnormality", 2: "LV Hypertrophy"}
        impacts = {0: 0.05, 1: 0.65, 2: 0.80}
        v = int(value)
        return labels.get(v, "Unknown"), impacts.get(v, 0.5)

    if field == "sex":
        return ("Male", 0.35) if value == 1 else ("Female", 0.15)

    return "—", 0.5


_FRIENDLY_NAMES: Dict[str, str] = {
    "age":      "Age",
    "sex":      "Sex",
    "cp":       "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol":     "Cholesterol",
    "fbs":      "Fasting Blood Sugar",
    "restecg":  "Resting ECG",
    "thalach":  "Max Heart Rate",
    "exang":    "Exercise Angina",
    "oldpeak":  "ST Depression",
    "slope":    "ST Slope",
    "ca":       "Vessels Blocked",
    "thal":     "Thalassemia",
}


# ---------------------------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------------------------
def _build_recommendations(risk_level: str, data: PredictRequest) -> List[str]:
    recs: List[str] = []

    if risk_level == "Low":
        recs = [
            "Great news! Maintain your current healthy lifestyle.",
            "Continue regular aerobic exercise (150+ min/week).",
            "Schedule annual cardiovascular check-ups.",
            "Eat a heart-healthy diet rich in fruits and vegetables.",
            "Keep stress levels in check with mindfulness or yoga.",
        ]
    elif risk_level == "Moderate":
        recs = [
            "Consult your doctor about your cardiovascular health.",
            "Increase physical activity to at least 150 min/week.",
            "Monitor cholesterol and blood pressure monthly.",
            "Reduce sodium and saturated fat intake.",
            "Consider a stress-reduction programme.",
        ]
        if data.chol >= 240:
            recs.insert(0, "Your cholesterol is high – discuss medication options with your doctor.")
        if data.trestbps >= 140:
            recs.insert(0, "Your blood pressure is elevated – track it daily and seek medical advice.")
    else:  # High
        recs = [
            "⚠️  Please consult a cardiologist or GP as soon as possible.",
            "Do not ignore chest pain, shortness of breath, or dizziness.",
            "Begin intensive cholesterol management under medical supervision.",
            "Adopt a low-sodium, low-saturated-fat diet immediately.",
            "Start a medically supervised cardiovascular exercise programme.",
            "Monitor blood pressure at home at least twice daily.",
        ]
        if data.exang == 1:
            recs.insert(1, "Exercise-induced angina detected – avoid strenuous activity without medical clearance.")
        if data.ca >= 2:
            recs.insert(1, "Multiple blocked vessels detected – further cardiac imaging may be needed.")
        if data.thal == 3:
            recs.insert(1, "Reversible thalassemia defect detected – nuclear stress test may be warranted.")

    return recs


# ---------------------------------------------------------------------------
# Main prediction function
# ---------------------------------------------------------------------------
def run_prediction(payload: PredictRequest) -> PredictResponse:
    model = get_model()

    # Build DataFrame so the model receives correctly named feature columns
    raw = {f: getattr(payload, f) for f in FEATURE_ORDER}
    df  = pd.DataFrame([raw], columns=FEATURE_ORDER)

    # Run inference
    proba      = model.predict_proba(df)[0]        # shape (2,)
    prediction = int(model.predict(df)[0])          # 0 or 1

    # Class 0 = Disease in this model
    risk_pct = round(float(proba[0]) * 100, 1)

    # Risk level classification
    if risk_pct <= 30:
        risk_level = "Low"
        message    = "Your assessment indicates a low cardiovascular risk. Keep up the great work!"
    elif risk_pct <= 60:
        risk_level = "Moderate"
        message    = "Your assessment indicates a moderate cardiovascular risk. Lifestyle changes are recommended."
    else:
        risk_level = "High"
        message    = "Your assessment indicates elevated cardiovascular risk. Please consult a healthcare professional soon."

    # Build contributors – rank by (feature_importance × per-feature impact)
    contributors: List[Contributor] = []
    data_dict = raw

    scored = []
    for feat, base_imp in FEATURE_IMPORTANCES.items():
        status, impact = _classify_field(feat, data_dict[feat])
        combined = base_imp * impact          # higher = more concerning
        scored.append((feat, status, impact, combined))

    # Sort descending by combined importance-impact score, take top 5
    scored.sort(key=lambda x: x[3], reverse=True)

    for feat, status, impact, _ in scored[:5]:
        contributors.append(
            Contributor(
                name=_FRIENDLY_NAMES[feat],
                value=str(data_dict[feat]),
                status=status,
                impact=round(impact, 2),
            )
        )

    recommendations = _build_recommendations(risk_level, payload)

    return PredictResponse(
        risk_percentage=risk_pct,
        prediction=prediction,
        risk_level=risk_level,
        message=message,
        contributors=contributors,
        recommendations=recommendations,
    )
