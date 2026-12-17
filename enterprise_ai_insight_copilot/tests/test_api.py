from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.database import Base, get_db
from api.main import app


def make_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app), engine


def test_create_and_get_analysis_run():
    client, engine = make_client()
    try:
        payload = {
            "dataset_name": "sample.csv",
            "rows_analyzed": 100,
            "anomalies_flagged": 2,
            "anomaly_rate": 2.0,
            "contamination": 0.05,
            "feature_columns": ["cloud_cost_usd", "cpu_utilization_pct"],
            "model_summary": {"algorithm": "Isolation Forest"},
            "anomalies": [
                {
                    "row_label": "CSV data row 10",
                    "anomaly_score": 0.24,
                    "record": {"cloud_cost_usd": 890.0, "is_anomaly": True},
                }
            ],
        }
        response = client.post("/api/v1/analysis-runs", json=payload)
        assert response.status_code == 201
        body = response.json()
        assert body["dataset_name"] == "sample.csv"
        assert len(body["anomalies"]) == 1

        detail = client.get(f"/api/v1/analysis-runs/{body['id']}")
        assert detail.status_code == 200
        assert detail.json()["anomalies"][0]["record_json"]["cloud_cost_usd"] == 890.0
    finally:
        client.close()
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_create_and_list_investigation():
    client, engine = make_client()
    try:
        response = client.post(
            "/api/v1/investigations",
            json={
                "row_label": "CSV data row 12",
                "record": {"cloud_cost_usd": 500},
                "report_markdown": "Review the unusual cost with the resource owner.",
                "tool_runs": [{"tool": "inspect_anomaly", "status": "completed"}],
                "evidence": [{"source": "policy.pdf", "page": 2, "text": "Review costs."}],
            },
        )
        assert response.status_code == 201
        report_id = response.json()["id"]
        listed = client.get("/api/v1/investigations")
        assert listed.status_code == 200
        assert listed.json()[0]["id"] == report_id
    finally:
        client.close()
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_reject_analysis_with_more_anomalies_than_rows():
    client, engine = make_client()
    try:
        response = client.post(
            "/api/v1/analysis-runs",
            json={
                "dataset_name": "bad.csv",
                "rows_analyzed": 2,
                "anomalies_flagged": 3,
                "anomaly_rate": 150,
                "contamination": 0.05,
                "feature_columns": ["cost"],
                "model_summary": {},
                "anomalies": [],
            },
        )
        assert response.status_code == 422
    finally:
        client.close()
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
