from fastapi import FastAPI
from pydantic import BaseModel
from app.scoring import score_contractor
from app.database import engine
from app.models import Contractor
from app.database import Base

Base.metadata.create_all(bind=engine)

app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ContractorInput(BaseModel):
    completion_rate: float
    avg_delay_days: float
    cost_overrun_percent: float
    milestone_adherence: float

    profit_margin: float
    debt_asset_ratio: float
    cash_flow_stability: float

    active_cases: float
    penalty_frequency: float
    blacklist_history: float
    compliance_violations: float

    delay_variance: float
    project_abandonment_rate: float
    repeat_contract_success_rate: float
    domain_experience_diversity_score: float

    total_engineers: float
    years_experience: float
    equipment_index: float
    iso_certifications: float


from fastapi import Depends
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models import Contractor


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.post("/score")
def get_score(data: ContractorInput, db: Session = Depends(get_db)):

    scores = score_contractor(data.dict())

    contractor = Contractor(
        **data.dict(),
        **scores
    )

    db.add(contractor)
    db.commit()
    db.refresh(contractor)

    return scores

