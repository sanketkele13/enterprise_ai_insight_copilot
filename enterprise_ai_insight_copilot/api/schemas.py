from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AnomalyRecordIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    row_label: str = Field(min_length=1, max_length=100)
    anomaly_score: float
    record: dict[str, Any]


class AnalysisRunCreate(BaseModel):
    dataset_name: str = Field(min_length=1, max_length=255)
    rows_analyzed: int = Field(ge=1, le=2_000_000)
    anomalies_flagged: int = Field(ge=0, le=2_000_000)
    anomaly_rate: float = Field(ge=0, le=100)
    contamination: float = Field(gt=0, le=0.5)
    feature_columns: list[str] = Field(default_factory=list, max_length=40)
    model_summary: dict[str, Any] = Field(default_factory=dict)
    anomalies: list[AnomalyRecordIn] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def validate_counts(self):
        if self.anomalies_flagged > self.rows_analyzed:
            raise ValueError("anomalies_flagged cannot exceed rows_analyzed")
        if len(self.anomalies) > self.anomalies_flagged:
            raise ValueError("anomaly detail count cannot exceed anomalies_flagged")
        return self


class AnalysisRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    dataset_name: str
    rows_analyzed: int
    anomalies_flagged: int
    anomaly_rate: float
    contamination: float
    feature_columns: list[str]
    model_summary: dict[str, Any]
    created_at: datetime


class AnomalyRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    analysis_run_id: str
    row_label: str
    anomaly_score: float
    record_json: dict[str, Any]
    created_at: datetime


class AnalysisRunDetail(AnalysisRunOut):
    anomalies: list[AnomalyRecordOut]


class InvestigationCreate(BaseModel):
    analysis_run_id: str | None = Field(default=None, max_length=36)
    row_label: str = Field(min_length=1, max_length=100)
    record: dict[str, Any]
    report_markdown: str = Field(min_length=1, max_length=200_000)
    tool_runs: list[dict[str, Any]] = Field(default_factory=list, max_length=30)
    evidence: list[dict[str, Any]] = Field(default_factory=list, max_length=30)


class InvestigationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    analysis_run_id: str | None
    row_label: str
    record_json: dict[str, Any]
    report_markdown: str
    tool_runs: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    created_at: datetime


class HealthOut(BaseModel):
    status: str
    database: str
