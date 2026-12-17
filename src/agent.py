from __future__ import annotations

import json
import math
import re
from typing import Any

import pandas as pd

from src.llm import generate_investigation_report
from src.rag import retrieve_passages


_ACTUAL_COST_FIELDS = (
    "cloud_cost_usd",
    "actual_cost_usd",
    "actual_cloud_cost_usd",
    "actual_spend_usd",
    "actual_cost",
    "actual_spend",
)
_EXPECTED_COST_FIELDS = (
    "expected_cost_usd",
    "budgeted_cost_usd",
    "budget_cost_usd",
    "expected_spend_usd",
    "expected_cost",
    "budget",
)


def _normalise_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def derive_cost_comparison(row: dict[str, Any]) -> dict[str, float | str] | None:
    """Calculate a transparent actual-vs-expected comparison when known fields exist."""
    normalised = {_normalise_name(key): value for key, value in row.items()}
    actual_key = next((key for key in _ACTUAL_COST_FIELDS if key in normalised), None)
    expected_key = next((key for key in _EXPECTED_COST_FIELDS if key in normalised), None)
    if actual_key is None or expected_key is None:
        return None

    actual = _as_float(normalised[actual_key])
    expected = _as_float(normalised[expected_key])
    if actual is None or expected is None:
        return None

    difference = actual - expected
    comparison: dict[str, float | str] = {
        "actual_field": actual_key,
        "expected_field": expected_key,
        "actual_value": round(actual, 4),
        "expected_value": round(expected, 4),
        "difference": round(difference, 4),
    }
    if expected != 0:
        comparison["percentage_difference"] = round((difference / abs(expected)) * 100, 2)
    else:
        comparison["percentage_difference"] = "not calculable because expected value is zero"
    return comparison


def _build_policy_queries(row_payload: dict[str, Any], comparison: dict | None) -> list[str]:
    feature_pairs = [
        f"{key}={value}" for key, value in row_payload.items()
        if key not in {"is_anomaly", "anomaly_score"} and value is not None
    ]
    feature_summary = "; ".join(feature_pairs[:10])
    queries = [
        "cloud cost anomaly policy threshold review trailing 30 day average minimum dollar difference investigation process",
        "cloud resource utilization policy low CPU high storage spend review approval escalation retention and owner responsibilities; observed record: "
        + feature_summary,
    ]
    if comparison:
        queries.append(
            "policy for reviewing cloud spend when actual cost is "
            f"{comparison['actual_value']} and expected cost is {comparison['expected_value']}; "
            "cost variance thresholds and required analyst actions"
        )
    return queries


def run_investigation(
    anomaly_row: pd.Series | dict[str, Any],
    row_label: str,
    feature_columns: list[str],
    total_rows: int,
    total_anomalies: int,
    collection: Any,
    embedding_model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
    chat_model: str = "qwen3.5:2b",
    passages_per_query: int = 3,
    max_evidence_passages: int = 6,
) -> dict[str, Any]:
    """Run a bounded investigation workflow using read-only, allowlisted tools.

    The workflow inspects one flagged CSV row, performs deterministic arithmetic where
    possible, retrieves related policy text, and asks the local LLM to synthesize a
    cited report. It never changes cloud resources or executes commands.
    """
    row_payload = {
        str(key): _json_safe(value)
        for key, value in dict(anomaly_row).items()
    }
    selected_features = [column for column in feature_columns if column in row_payload]
    observed = {column: row_payload.get(column) for column in selected_features}
    comparison = derive_cost_comparison(row_payload)

    tool_runs: list[dict[str, str]] = [
        {
            "tool": "inspect_anomaly",
            "status": "completed",
            "summary": f"Captured {len(observed)} selected feature values for {row_label}.",
        }
    ]

    if comparison is not None:
        percentage = comparison["percentage_difference"]
        percentage_text = (
            f"{percentage}%" if isinstance(percentage, (int, float)) else str(percentage)
        )
        tool_runs.append(
            {
                "tool": "calculate_cost_variance",
                "status": "completed",
                "summary": (
                    f"Calculated actual minus expected: {comparison['difference']}; "
                    f"percentage difference: {percentage_text}."
                ),
            }
        )
    else:
        tool_runs.append(
            {
                "tool": "calculate_cost_variance",
                "status": "skipped",
                "summary": "Recognized actual-cost and expected-cost columns were not both present.",
            }
        )

    retrieved: dict[tuple[str, int | str, str], dict[str, Any]] = {}
    queries = _build_policy_queries(row_payload, comparison)
    for query_number, query in enumerate(queries, start=1):
        try:
            matches = retrieve_passages(
                collection=collection,
                question=query,
                embedding_model=embedding_model,
                base_url=base_url,
                top_k=passages_per_query,
            )
        except Exception as exc:
            raise RuntimeError(f"Policy retrieval failed on search {query_number}: {exc}") from exc

        for passage in matches:
            key = (
                str(passage.get("source", "Unknown document")),
                passage.get("page", "?"),
                str(passage.get("text", "")).strip(),
            )
            existing = retrieved.get(key)
            if existing is None or float(passage.get("distance", 1.0)) < float(existing.get("distance", 1.0)):
                retrieved[key] = passage

    evidence = sorted(
        retrieved.values(),
        key=lambda item: float(item.get("distance", 1.0)),
    )[:max_evidence_passages]

    tool_runs.append(
        {
            "tool": "search_policy_documents",
            "status": "completed" if evidence else "no_results",
            "summary": f"Retrieved {len(evidence)} unique policy passages from {len(queries)} targeted searches.",
        }
    )

    context = {
        "row_label": row_label,
        "rows_analyzed": int(total_rows),
        "total_anomalies_flagged": int(total_anomalies),
        "selected_features": selected_features,
        "observed_values": observed,
        "is_anomaly": row_payload.get("is_anomaly"),
        "anomaly_score": row_payload.get("anomaly_score"),
        "cost_comparison_calculated_by_code": comparison,
    }

    report = generate_investigation_report(
        anomaly_context=context,
        passages=evidence,
        model_name=chat_model,
        base_url=base_url,
    )
    tool_runs.append(
        {
            "tool": "synthesize_investigation_report",
            "status": "completed",
            "summary": "Generated an evidence-based analyst report with local Qwen.",
        }
    )

    return {
        "report": report,
        "tool_runs": tool_runs,
        "passages": evidence,
        "context": context,
    }
