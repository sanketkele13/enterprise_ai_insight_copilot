from __future__ import annotations

from datetime import datetime, timezone
import uuid

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    rows_analyzed: Mapped[int] = mapped_column(Integer, nullable=False)
    anomalies_flagged: Mapped[int] = mapped_column(Integer, nullable=False)
    anomaly_rate: Mapped[float] = mapped_column(Float, nullable=False)
    contamination: Mapped[float] = mapped_column(Float, nullable=False)
    feature_columns: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    model_summary: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    anomalies: Mapped[list["AnomalyRecord"]] = relationship(
        back_populates="analysis_run", cascade="all, delete-orphan"
    )
    investigations: Mapped[list["InvestigationReport"]] = relationship(back_populates="analysis_run")


class AnomalyRecord(Base):
    __tablename__ = "anomaly_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    analysis_run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    row_label: Mapped[str] = mapped_column(String(100), nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    record_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    analysis_run: Mapped[AnalysisRun] = relationship(back_populates="anomalies")


class InvestigationReport(Base):
    __tablename__ = "investigation_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    analysis_run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("analysis_runs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    row_label: Mapped[str] = mapped_column(String(100), nullable=False)
    record_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    report_markdown: Mapped[str] = mapped_column(Text, nullable=False)
    tool_runs: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    evidence: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    analysis_run: Mapped[AnalysisRun | None] = relationship(back_populates="investigations")
