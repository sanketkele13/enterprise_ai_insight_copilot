from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv

# Load project .env before importing the database module (which reads DATABASE_URL).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

from fastapi import Depends, FastAPI, HTTPException, Query, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from api.database import get_db, init_db
from api.models import AnalysisRun, AnomalyRecord, InvestigationReport
from api.schemas import (
    AnalysisRunCreate,
    AnalysisRunDetail,
    AnalysisRunOut,
    HealthOut,
    InvestigationCreate,
    InvestigationOut,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Enterprise AI Insight Copilot API",
    version="1.0.0",
    description=(
        "Local development API for storing anomaly analysis runs and AI investigation reports. "
        "This prototype has no authentication; keep it bound to localhost."
    ),
    lifespan=lifespan,
)

DbSession = Annotated[Session, Depends(get_db)]


@app.get("/", tags=["system"])
def root():
    return {"name": "Enterprise AI Insight Copilot API", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthOut, tags=["system"])
def health(db: DbSession):
    try:
        db.execute(text("SELECT 1"))
        return HealthOut(status="ok", database="connected")
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database connection failed") from exc


@app.post(
    "/api/v1/analysis-runs",
    response_model=AnalysisRunDetail,
    status_code=status.HTTP_201_CREATED,
    tags=["analysis"],
)
def create_analysis_run(payload: AnalysisRunCreate, db: DbSession):
    run = AnalysisRun(
        dataset_name=payload.dataset_name,
        rows_analyzed=payload.rows_analyzed,
        anomalies_flagged=payload.anomalies_flagged,
        anomaly_rate=payload.anomaly_rate,
        contamination=payload.contamination,
        feature_columns=payload.feature_columns,
        model_summary=payload.model_summary,
    )
    for item in payload.anomalies:
        run.anomalies.append(
            AnomalyRecord(
                row_label=item.row_label,
                anomaly_score=item.anomaly_score,
                record_json=item.record,
            )
        )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


@app.get("/api/v1/analysis-runs", response_model=list[AnalysisRunOut], tags=["analysis"])
def list_analysis_runs(
    db: DbSession,
    limit: int = Query(default=20, ge=1, le=100),
):
    statement = select(AnalysisRun).order_by(AnalysisRun.created_at.desc()).limit(limit)
    return list(db.scalars(statement).all())


@app.get("/api/v1/analysis-runs/{run_id}", response_model=AnalysisRunDetail, tags=["analysis"])
def get_analysis_run(run_id: str, db: DbSession):
    run = db.get(AnalysisRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Analysis run not found")
    return run


@app.get(
    "/api/v1/analysis-runs/{run_id}/anomalies",
    tags=["analysis"],
)
def list_anomalies(run_id: str, db: DbSession):
    if db.get(AnalysisRun, run_id) is None:
        raise HTTPException(status_code=404, detail="Analysis run not found")
    statement = (
        select(AnomalyRecord)
        .where(AnomalyRecord.analysis_run_id == run_id)
        .order_by(AnomalyRecord.anomaly_score.desc())
    )
    return list(db.scalars(statement).all())


@app.post(
    "/api/v1/investigations",
    response_model=InvestigationOut,
    status_code=status.HTTP_201_CREATED,
    tags=["investigations"],
)
def create_investigation(payload: InvestigationCreate, db: DbSession):
    if payload.analysis_run_id and db.get(AnalysisRun, payload.analysis_run_id) is None:
        raise HTTPException(status_code=404, detail="Linked analysis run not found")
    item = InvestigationReport(
        analysis_run_id=payload.analysis_run_id,
        row_label=payload.row_label,
        record_json=payload.record,
        report_markdown=payload.report_markdown,
        tool_runs=payload.tool_runs,
        evidence=payload.evidence,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@app.get("/api/v1/investigations", response_model=list[InvestigationOut], tags=["investigations"])
def list_investigations(
    db: DbSession,
    limit: int = Query(default=20, ge=1, le=100),
):
    statement = select(InvestigationReport).order_by(InvestigationReport.created_at.desc()).limit(limit)
    return list(db.scalars(statement).all())


@app.get("/api/v1/investigations/{investigation_id}", response_model=InvestigationOut, tags=["investigations"])
def get_investigation(investigation_id: str, db: DbSession):
    item = db.get(InvestigationReport, investigation_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Investigation report not found")
    return item
