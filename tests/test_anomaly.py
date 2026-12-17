import pandas as pd

from src.anomaly import analyze_dataframe


def test_analyze_dataframe_adds_anomaly_columns():
    frame = pd.DataFrame(
        {
            "usage": [10, 11, 9, 10, 12, 11, 10, 9, 11, 500],
            "cost": [100, 105, 98, 102, 110, 108, 101, 99, 104, 9000],
        }
    )
    result, summary = analyze_dataframe(frame, ["usage", "cost"], contamination=0.1)
    assert "is_anomaly" in result.columns
    assert "anomaly_score" in result.columns
    assert result["is_anomaly"].sum() >= 1
    assert summary["rows_fitted"] == 10
