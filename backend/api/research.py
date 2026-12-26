from pathlib import Path

import pandas as pd

from fastapi import APIRouter, HTTPException, Query


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS = PROJECT_ROOT / "reports"

router = APIRouter(
    prefix="/api/research",
    tags=["Research"],
)


def read_json(relative_path: str):
    path = REPORTS / relative_path

    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Research artifact unavailable: {relative_path}",
        )

    try:
        import json

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read research artifact: {relative_path}",
        ) from exc


def read_csv(relative_path: str):
    path = REPORTS / relative_path

    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Research artifact unavailable: {relative_path}",
        )

    try:
        frame = pd.read_csv(path)

        frame = frame.astype(object).where(
            pd.notna(frame),
            None,
        )

        return frame.to_dict(orient="records")

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read research artifact: {relative_path}",
        ) from exc


@router.get("/overview")
def research_overview():
    return {
        "baseline": {
            "metrics": read_json(
                "baseline/evaluation/baseline_metrics.json"
            ),
            "metadata": read_json(
                "baseline/artifacts/metadata.json"
            ),
        },
        "sprint2": read_json(
            "sprint2/evaluation/experimental_summary.json"
        ),
        "sprint3": read_json(
            "sprint3/intervention_evaluation/intervention_summary.json"
        ),
        "manifest": read_json(
            "sprint5/evaluation_manifest.json"
        ),
    }


@router.get("/diagnostics")
def research_diagnostics():
    return read_csv(
        "sprint5/integrated_diagnostic_performance.csv"
    )


@router.get("/interventions")
def research_interventions():
    return {
        "summary": read_json(
            "sprint3/intervention_evaluation/intervention_summary.json"
        ),
        "integrated": read_csv(
            "sprint5/integrated_intervention_verification.csv"
        ),
    }


@router.get("/confidence-intervals")
def research_confidence_intervals(
    sprint: int = Query(..., ge=2, le=4),
):
    if sprint == 2:
        path = (
            "sprint5/statistical_analysis/"
            "sprint2_bootstrap_estimates.csv"
        )
    elif sprint == 4:
        path = (
            "sprint5/statistical_analysis/"
            "sprint4_bootstrap_estimates.csv"
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="Supported sprints are 2 and 4.",
        )

    if sprint not in (2, 4):
        raise HTTPException(
            status_code=400,
            detail="Supported sprints are 2 and 4.",
        )

    return read_csv(path)
