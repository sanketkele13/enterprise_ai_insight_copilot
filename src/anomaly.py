from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def analyze_dataframe(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
    contamination: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit an Isolation Forest and return a copy with anomaly labels and scores.

    The output score is -decision_function, so larger values are more unusual.
    """
    if not 0.0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5")
    if not feature_columns:
        raise ValueError("Select at least one numeric feature column.")
    missing = [column for column in feature_columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"These selected columns are missing: {', '.join(missing)}")

    features = dataframe[feature_columns].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    if features.isna().all(axis=0).any():
        bad_columns = features.columns[features.isna().all(axis=0)].tolist()
        raise ValueError(
            "These selected columns contain no usable numeric values: "
            + ", ".join(bad_columns)
        )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "detector",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(features)
    predictions = pipeline.predict(features)
    decision_scores = pipeline.decision_function(features)

    output = dataframe.copy()
    output["is_anomaly"] = predictions == -1
    output["anomaly_score"] = -decision_scores

    summary: dict[str, object] = {
        "feature_columns": feature_columns,
        "contamination_setting": contamination,
        "rows_fitted": len(dataframe),
        "anomalies_flagged": int((predictions == -1).sum()),
        "algorithm": "Isolation Forest",
    }
    return output, summary
