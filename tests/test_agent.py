from src.agent import derive_cost_comparison


def test_derive_cost_comparison_with_cloud_cost_fields():
    result = derive_cost_comparison(
        {"cloud_cost_usd": 890.0, "expected_cost_usd": 125.0}
    )
    assert result is not None
    assert result["difference"] == 765.0
    assert result["percentage_difference"] == 612.0


def test_derive_cost_comparison_returns_none_without_both_fields():
    assert derive_cost_comparison({"cloud_cost_usd": 100.0}) is None


def test_derive_cost_comparison_handles_zero_expected_value():
    result = derive_cost_comparison(
        {"actual_cost_usd": 100.0, "budgeted_cost_usd": 0.0}
    )
    assert result is not None
    assert result["difference"] == 100.0
    assert result["percentage_difference"] == "not calculable because expected value is zero"


def test_run_investigation_uses_policy_retrieval_and_returns_tool_log(monkeypatch):
    import pandas as pd
    import src.agent as agent

    monkeypatch.setattr(
        agent,
        "retrieve_passages",
        lambda **kwargs: [
            {
                "source": "cloud_policy.pdf",
                "page": 2,
                "text": "Review unusual cloud spending against the trailing average.",
                "distance": 0.2,
            }
        ],
    )
    monkeypatch.setattr(
        agent,
        "generate_investigation_report",
        lambda **kwargs: "Investigation summary\nObserved data is unusual; review the policy.",
    )

    result = agent.run_investigation(
        anomaly_row=pd.Series(
            {
                "cloud_cost_usd": 250.0,
                "expected_cost_usd": 100.0,
                "cpu_utilization_pct": 8.0,
                "is_anomaly": True,
                "anomaly_score": 0.21,
            }
        ),
        row_label="CSV data row 12",
        feature_columns=["cloud_cost_usd", "expected_cost_usd", "cpu_utilization_pct"],
        total_rows=120,
        total_anomalies=6,
        collection=object(),
    )

    assert "Investigation summary" in result["report"]
    assert result["context"]["cost_comparison_calculated_by_code"]["difference"] == 150.0
    assert len(result["passages"]) == 1
    assert [item["tool"] for item in result["tool_runs"]] == [
        "inspect_anomaly",
        "calculate_cost_variance",
        "search_policy_documents",
        "synthesize_investigation_report",
    ]
