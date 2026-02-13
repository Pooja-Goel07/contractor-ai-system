import numpy as np
import pandas as pd
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "FATTS_AI_ENGINE" / "models"

performance_model = joblib.load(MODEL_PATH / "performance_model.pkl")
financial_model = joblib.load(MODEL_PATH / "financial_model.pkl")
reliability_model = joblib.load(MODEL_PATH / "reliability_model.pkl")
risk_model = joblib.load(MODEL_PATH / "risk_model.pkl")


# Load full training dataset ONCE for scaling
DATA_PATH = BASE_DIR / "FATTS_AI_ENGINE" / "data" / "processed" / "engineered_contractors.csv"
full_data = pd.read_csv(DATA_PATH)


def normalize(series, full_series):
    return 100 * (series - full_series.min()) / (
        full_series.max() - full_series.min()
    )


def ai_approval(score):
    if score >= 75:
        return "APPROVED - High Competence"
    elif score >= 60:
        return "CONDITIONAL APPROVAL"
    else:
        return "REJECTED - High Risk"


def score_contractor(data_dict: dict):

    df = pd.DataFrame([data_dict])

    # -------- Feature Engineering --------
    df["delay_cost_interaction"] = (
        df["avg_delay_days"] * df["cost_overrun_percent"]
    )

    df["financial_stress_index"] = (
        df["debt_asset_ratio"] * (1 - df["cash_flow_stability"])
    )

    # -------- Performance --------
    performance_features = [
        "completion_rate",
        "avg_delay_days",
        "cost_overrun_percent",
        "milestone_adherence",
        "delay_cost_interaction",
    ]

    df["performance_score"] = (
        performance_model.predict_proba(df[performance_features])[:, 1] * 100
    )

    # -------- Financial --------
    financial_features = [
        "profit_margin",
        "debt_asset_ratio",
        "cash_flow_stability",
        "financial_stress_index",
    ]

    failure_proba = financial_model.predict_proba(df[financial_features])[:, 1]
    df["financial_score"] = (1 - failure_proba) * 100

    # -------- Risk --------
    risk_features = [
        "active_cases",
        "penalty_frequency",
        "blacklist_history",
        "compliance_violations",
    ]

    full_risk_raw = risk_model.decision_function(full_data[risk_features])
    global_min = full_risk_raw.min()
    global_max = full_risk_raw.max()

    risk_raw = risk_model.decision_function(df[risk_features])
    df["risk_score"] = (
        (risk_raw - global_min) / (global_max - global_min)
    ) * 100

    # -------- Reliability --------
    reliability_features = [
        "delay_variance",
        "project_abandonment_rate",
        "repeat_contract_success_rate",
        "domain_experience_diversity_score",
    ]

    df["reliability_score"] = (
        reliability_model.predict_proba(df[reliability_features])[:, 1] * 100
    )

    # -------- Technical --------
    df["technical_score"] = (
        0.30 * normalize(df["total_engineers"], full_data["total_engineers"])
        + 0.25 * normalize(df["years_experience"], full_data["years_experience"])
        + 0.25 * normalize(df["equipment_index"], full_data["equipment_index"])
        + 0.20 * normalize(df["iso_certifications"], full_data["iso_certifications"])
    )

    # -------- Final Hybrid --------
    df["competence_score"] = (
        0.30 * df["performance_score"]
        + 0.25 * df["financial_score"]
        + 0.15 * df["risk_score"]
        + 0.15 * df["reliability_score"]
        + 0.15 * df["technical_score"]
    )

    df["ai_decision"] = df["competence_score"].apply(ai_approval)

    return df[
        [
            "performance_score",
            "financial_score",
            "risk_score",
            "technical_score",
            "reliability_score",
            "competence_score",
            "ai_decision",
        ]
    ].to_dict(orient="records")[0]
