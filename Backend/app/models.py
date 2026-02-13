from sqlalchemy import Column, Integer, Float, String
from app.database import Base


class Contractor(Base):
    __tablename__ = "contractors"

    id = Column(Integer, primary_key=True, index=True)

    # ---- Raw Inputs ----
    completion_rate = Column(Float)
    avg_delay_days = Column(Float)
    cost_overrun_percent = Column(Float)
    milestone_adherence = Column(Float)

    profit_margin = Column(Float)
    debt_asset_ratio = Column(Float)
    cash_flow_stability = Column(Float)

    active_cases = Column(Float)
    penalty_frequency = Column(Float)
    blacklist_history = Column(Float)
    compliance_violations = Column(Float)

    delay_variance = Column(Float)
    project_abandonment_rate = Column(Float)
    repeat_contract_success_rate = Column(Float)
    domain_experience_diversity_score = Column(Float)

    total_engineers = Column(Float)
    years_experience = Column(Float)
    equipment_index = Column(Float)
    iso_certifications = Column(Float)

    # ---- AI Outputs ----
    performance_score = Column(Float)
    financial_score = Column(Float)
    risk_score = Column(Float)
    reliability_score = Column(Float)
    technical_score = Column(Float)
    competence_score = Column(Float)
    ai_decision = Column(String(100))
