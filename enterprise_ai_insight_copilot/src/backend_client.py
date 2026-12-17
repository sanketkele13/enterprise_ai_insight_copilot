from __future__ import annotations

from typing import Any

import requests


def check_backend(base_url: str, timeout_seconds: int = 5) -> dict[str, Any]:
    response = requests.get(base_url.rstrip("/") + "/health", timeout=timeout_seconds)
    response.raise_for_status()
    return response.json()


def save_analysis_run(base_url: str, payload: dict[str, Any], timeout_seconds: int = 20) -> dict[str, Any]:
    response = requests.post(
        base_url.rstrip("/") + "/api/v1/analysis-runs",
        json=payload,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return response.json()


def save_investigation(base_url: str, payload: dict[str, Any], timeout_seconds: int = 20) -> dict[str, Any]:
    response = requests.post(
        base_url.rstrip("/") + "/api/v1/investigations",
        json=payload,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return response.json()


def json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalar values and missing values into JSON-safe values."""
    try:
        import pandas as pd
        import numpy as np

        if value is None or pd.isna(value):
            return None
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
    except (ImportError, TypeError, ValueError):
        pass
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (ValueError, TypeError):
            pass
    return value
