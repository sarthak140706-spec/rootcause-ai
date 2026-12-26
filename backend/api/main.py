from pathlib import Path
from datetime import datetime, timezone
import tempfile

import pandas as pd

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.api.config import (
    settings,
)

from backend.api.schemas import (
    DashboardResponse,
    DatasetSummaryResponse,
    FailureSimulationRequest,
    HealthResponse,
    InvestigateRequest,
)

from backend.api.state import (
    app_state,
)

from backend.api.report_generator import (
    generate_investigation_pdf,
)

from backend.agents.orchestrator import (
    load_orchestrator,
)

from backend.core.recommendations.engine import (
    load_recommendation_engine,
)

from backend.core.simulation.simulator import (
    load_failure_simulator,
)



from backend.api.research import router as research_router
# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ai4i_processed.csv"
)


# ============================================================
# FastAPI App
# ============================================================

app = FastAPI(
    title=settings.app_name + " API",
    description=(
        "Agentic AI platform for industrial "
        "failure detection and root-cause investigation."
    ),
    version="1.0.0",
)



app.include_router(research_router)
# ============================================================
# CORS
# ============================================================

allowed_origins = [
    settings.frontend_origin,
]

# During local development, also support the
# 127.0.0.1 version of the Vite frontend.
if settings.environment.lower() == "development":

    local_origin = (
        "http://127.0.0.1:5173"
    )

    lan_origin = (
        "http://192.168.137.1:5173"
    )

    if lan_origin not in allowed_origins:
        allowed_origins.append(
            lan_origin
        )
    if local_origin not in allowed_origins:
        allowed_origins.append(
            local_origin
        )


app.add_middleware(
    CORSMiddleware,

    allow_origins=
        allowed_origins,

    allow_credentials=True,

    allow_methods=[
        "*",
    ],

    allow_headers=[
        "*",
    ],
)


# ============================================================
# Load Core Engines Once
# ============================================================

orchestrator = (
    load_orchestrator()
)

recommendation_engine = (
    load_recommendation_engine()
)

failure_simulator = (
    load_failure_simulator()
)


# ============================================================
# Dataset
# ============================================================

def load_dataset():

    if not PROCESSED_DATA_PATH.exists():

        raise HTTPException(
            status_code=500,
            detail=(
                "Processed AI4I dataset "
                "was not found."
            ),
        )

    return pd.read_csv(
        PROCESSED_DATA_PATH
    )


# ============================================================
# Asset Mapping
# ============================================================

def asset_from_record(
    record: dict,
):

    try:

        udi = int(
            record.get(
                "UDI",
                0,
            )
        )

    except Exception:

        udi = 0

    asset_id = (
        f"MC-{udi:05d}"
    )

    return {
        "id":
            asset_id,

        "name":
            f"Machine {asset_id}",
    }


# ============================================================
# Severity
# ============================================================

def sanitize_severity(
    severity,
):

    severity = str(
        severity
        or "medium"
    ).lower()

    allowed = {
        "critical",
        "high",
        "medium",
        "low",
    }

    if severity not in allowed:

        severity = (
            "medium"
        )

    return severity


# ============================================================
# Investigation Adapter
# ============================================================

def normalize_investigation(
    raw_result: dict,
    record: dict,
):

    """
    Convert internal RootCause AI objects into the
    TypeScript API contract expected by the frontend.
    """

    # --------------------------------------------------------
    # Root cause
    # --------------------------------------------------------

    root = (
        raw_result.get(
            "root_cause"
        )
        or {}
    )

    root_cause = {
        "name":
            root.get(
                "name",
                "Unknown",
            ),

        "confidence":
            float(
                root.get(
                    "confidence",
                    0,
                )
            ),
    }

    # --------------------------------------------------------
    # Alternative causes
    # --------------------------------------------------------

    alternatives = []

    for cause in raw_result.get(
        "alternative_causes",
        [],
    ):

        alternatives.append(
            {
                "name":
                    cause.get(
                        "name",
                        "Unknown",
                    ),

                "confidence":
                    float(
                        cause.get(
                            "confidence",
                            0,
                        )
                    ),
            }
        )

    # --------------------------------------------------------
    # Anomaly
    # --------------------------------------------------------

    anomaly_data = {}

    # Retrieve anomaly information from the Anomaly Agent.

    for agent in raw_result.get(
        "agents",
        [],
    ):

        if (
            agent.get("name")
            == "Anomaly Agent"
        ):

            anomaly_data = (
                agent.get(
                    "data",
                    {},
                )
                or {}
            )

            break

    dominant = anomaly_data.get(
        "dominant_parameter",
        {},
    )

    if isinstance(
        dominant,
        dict,
    ):

        parameter_name = (
            dominant.get(
                "feature",
                "Unknown",
            )
        )

        current_value = float(
            dominant.get(
                "current_value",
                record.get(
                    parameter_name,
                    0,
                ),
            )
        )

        previous_value = float(
            dominant.get(
                "baseline_value",
                current_value,
            )
        )

    else:

        parameter_name = str(
            dominant
            or "Unknown"
        )

        current_value = float(
            record.get(
                parameter_name,
                0,
            )
        )

        previous_value = (
            current_value
        )

    anomaly = {
        "parameter":
            parameter_name,

        "previous_value":
            previous_value,

        "current_value":
            current_value,

        "anomaly_score":
            float(
                anomaly_data.get(
                    "anomaly_score",
                    0,
                )
            ),
    }

    # --------------------------------------------------------
    # Evidence
    # --------------------------------------------------------

    evidence = []

    for item in raw_result.get(
        "evidence",
        [],
    ):

        importance = float(
            item.get(
                "importance",
                0,
            )
        )

        evidence.append(
            {
                "feature":
                    str(
                        item.get(
                            "feature",
                            "Unknown",
                        )
                    ),

                "description":
                    str(
                        item.get(
                            "description",
                            "",
                        )
                    ),

                "importance":
                    importance,

                "type":
                    item.get(
                        "type"
                    ),

                "change":
                    item.get(
                        "change"
                    ),
            }
        )

    # --------------------------------------------------------
    # XAI
    # --------------------------------------------------------

    xai = []

    for item in raw_result.get(
        "xai",
        [],
    ):

        contribution = (
            item.get(
                "contribution"
            )
        )

        if contribution is None:

            contribution = (
                item.get(
                    "importance",
                    0,
                )
            )

        contribution_value = float(
            contribution
        )

        # Normalize fractional values to percentages.
        if abs(
            contribution_value
        ) <= 1:

            contribution_value *= 100

        xai.append(
            {
                "feature":
                    str(
                        item.get(
                            "feature",
                            "Unknown",
                        )
                    ),

                "contribution":
                    round(
                        contribution_value,
                        2,
                    ),
            }
        )

    # --------------------------------------------------------
    # Sprint 9 Recommendations
    # --------------------------------------------------------

    recommendation_input = {
        "root_cause":
            root,

        "anomaly":
            anomaly_data,
    }

    recommendation_result = (
        recommendation_engine
        .generate(
            recommendation_input
        )
    )

    severity = sanitize_severity(
        recommendation_result.get(
            "severity",
            "medium",
        )
    )

    recommendations = []

    for item in recommendation_result.get(
        "recommendations",
        [],
    ):

        recommendations.append(
            {
                "priority":
                    sanitize_severity(
                        item.get(
                            "priority"
                        )
                    ),

                "action":
                    str(
                        item.get(
                            "action",
                            "",
                        )
                    ),

                "reason":
                    str(
                        item.get(
                            "reason",
                            "",
                        )
                    ),

                "expected_impact":
                    item.get(
                        "expected_impact"
                    ),

                "status":
                    item.get(
                        "status",
                        "pending",
                    ),
            }
        )

    # --------------------------------------------------------
    # Agent Timeline
    # --------------------------------------------------------

    agents = []

    for agent in raw_result.get(
        "agents",
        [],
    ):

        status = str(
            agent.get(
                "status",
                "completed",
            )
        ).lower()

        if status not in {
            "waiting",
            "analyzing",
            "completed",
            "failed",
        }:

            status = (
                "completed"
            )

        agents.append(
            {
                "name":
                    str(
                        agent.get(
                            "name",
                            "Agent",
                        )
                    ),

                "status":
                    status,

                "question":
                    agent.get(
                        "question"
                    ),

                "result":
                    agent.get(
                        "result"
                    ),
            }
        )

    # --------------------------------------------------------
    # Asset
    # --------------------------------------------------------

    asset = (
        raw_result.get(
            "asset"
        )
        or asset_from_record(
            record
        )
    )

    # --------------------------------------------------------
    # Timestamps
    # --------------------------------------------------------

    now = datetime.now(
        timezone.utc
    ).isoformat()

    return {
        "incident_id":
            raw_result.get(
                "incident_id",
                "RC-UNKNOWN",
            ),

        "status":
            raw_result.get(
                "status",
                "completed",
            ),

        "severity":
            severity,

        "asset":
            asset,

        "anomaly":
            anomaly,

        "root_cause":
            root_cause,

        "alternative_causes":
            alternatives,

        "evidence":
            evidence,

        "xai":
            xai,

        "recommendations":
            recommendations,

        "agents":
            agents,

        "started_at":
            raw_result.get(
                "started_at",
                now,
            ),

        "completed_at":
            raw_result.get(
                "completed_at",
                now,
            ),
    }


# ============================================================
# Run Full Agentic Investigation
# ============================================================

def run_investigation(
    record: dict,
    incident_id=None,
):

    raw = (
        orchestrator.investigate(
            record,
            incident_id=incident_id,
        )
    )

    result = (
        normalize_investigation(
            raw,
            record,
        )
    )

    # Persist investigation in SQLite.
    app_state.save_investigation(
        result
    )

    return result


# ============================================================
# Root
# ============================================================

@app.get("/")
def root():

    return {
        "application":
            settings.app_name,

        "api":
            "online",

        "environment":
            settings.environment,

        "version":
            "1.0.0",

        "docs":
            "/docs",
    }


# ============================================================
# Health
# ============================================================

@app.get(
    "/api/health",
    response_model=HealthResponse,
)
def health():

    return {
        "status":
            "online"
    }


# ============================================================
# Dashboard
# ============================================================

@app.get(
    "/api/dashboard",
    response_model=DashboardResponse,
)
def dashboard():

    df = (
        load_dataset()
    )

    total = len(
        df
    )

    failures = int(
        df[
            "Machine failure"
        ].sum()
    )

    normal = (
        total
        - failures
    )

    operational_health = (
        normal
        / total
        * 100
        if total
        else 0
    )

    critical_issues = int(
        (
            df[
                [
                    "HDF",
                    "PWF",
                    "OSF",
                ]
            ]
            .sum(
                axis=1
            )
            > 0
        ).sum()
    )

    return {
        "operational_health":
            round(
                operational_health,
                2,
            ),

        "active_anomalies":
            failures,

        "critical_issues":
            critical_issues,

        "assets_monitored":
            total,
    }


# ============================================================
# Analyze
# ============================================================

@app.post(
    "/api/analyze"
)
def analyze():

    df = (
        load_dataset()
    )

    failures = df[
        df[
            "Machine failure"
        ]
        == 1
    ]

    if failures.empty:

        raise HTTPException(
            status_code=404,
            detail=(
                "No failure records "
                "available."
            ),
        )

    record = (
        failures
        .sample(
            n=1,
            random_state=None,
        )
        .iloc[0]
        .to_dict()
    )

    try:

        return (
            run_investigation(
                record
            )
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(
                exc
            ),
        ) from exc


# ============================================================
# Investigate
# ============================================================

@app.post(
    "/api/investigate"
)
def investigate(
    request: InvestigateRequest,
):

    existing = (
        app_state
        .get_investigation(
            request.incident_id
        )
    )

    if existing:

        return existing

    # Also allow MC-xxxxx or numeric UDI lookup.

    numeric = "".join(
        char
        for char in request.incident_id
        if char.isdigit()
    )

    if not numeric:

        raise HTTPException(
            status_code=404,
            detail=(
                "Incident or asset "
                "could not be resolved."
            ),
        )

    udi = int(
        numeric
    )

    df = (
        load_dataset()
    )

    rows = df[
        df[
            "UDI"
        ]
        == udi
    ]

    if rows.empty:

        raise HTTPException(
            status_code=404,
            detail=(
                "Matching machine record "
                "was not found."
            ),
        )

    record = (
        rows
        .iloc[0]
        .to_dict()
    )

    try:

        return (
            run_investigation(
                record,
                incident_id=
                    request.incident_id,
            )
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(
                exc
            ),
        ) from exc


# ============================================================
# List Investigations
# ============================================================

@app.get(
    "/api/investigations"
)
def investigations():

    return (
        app_state
        .get_all_investigations()
    )


# ============================================================
# Investigation Detail
# ============================================================

@app.get(
    "/api/investigations/{incident_id}"
)
def investigation_detail(
    incident_id: str,
):

    result = (
        app_state
        .get_investigation(
            incident_id
        )
    )

    if result is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Investigation not found."
            ),
        )

    return result


# ============================================================
# XAI
# ============================================================

@app.get(
    "/api/investigations/{incident_id}/explanation"
)
def explanation(
    incident_id: str,
):

    result = (
        app_state
        .get_investigation(
            incident_id
        )
    )

    if result is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Investigation not found."
            ),
        )

    return result.get(
        "xai",
        [],
    )


# ============================================================
# Recommendations
# ============================================================

@app.get(
    "/api/investigations/{incident_id}/recommendations"
)
def recommendations(
    incident_id: str,
):

    result = (
        app_state
        .get_investigation(
            incident_id
        )
    )

    if result is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Investigation not found."
            ),
        )

    return result.get(
        "recommendations",
        [],
    )


# ============================================================
# Anomaly List
# ============================================================

@app.get(
    "/api/anomalies"
)
def anomalies():

    # Return previously investigated anomalies.
    # Avoid running expensive investigations
    # automatically whenever the page loads.

    return (
        app_state
        .get_all_investigations()
    )


# ============================================================
# Upload
# ============================================================

@app.post(
    "/api/upload",
    response_model=
        DatasetSummaryResponse,
)
async def upload(
    file: UploadFile = File(...),
):

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail=(
                "Filename missing."
            ),
        )

    if not (
        file.filename
        .lower()
        .endswith(
            ".csv"
        )
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "Only CSV datasets "
                "are supported."
            ),
        )

    content = (
        await file.read()
    )

    size_mb = (
        len(
            content
        )
        / 1048576
    )

    with tempfile.NamedTemporaryFile(
        suffix=".csv",
        delete=False,
    ) as temp:

        temp.write(
            content
        )

        path = Path(
            temp.name
        )

    try:

        df = pd.read_csv(
            path
        )

    except Exception as exc:

        path.unlink(
            missing_ok=True
        )

        raise HTTPException(
            status_code=400,
            detail=(
                "Unable to parse CSV."
            ),
        ) from exc

    path.unlink(
        missing_ok=True
    )

    # Runtime-only uploaded dataset.
    app_state.set_dataset(
        df.copy()
    )

    missing_values = int(
        df
        .isnull()
        .sum()
        .sum()
    )

    duplicates = int(
        df
        .duplicated()
        .sum()
    )

    numeric_features = len(
        df.select_dtypes(
            include="number"
        ).columns
    )

    timestamp_column = ""

    for column in df.columns:

        lowered = (
            column.lower()
        )

        if (
            "timestamp"
            in lowered
            or "date"
            in lowered
            or "time"
            in lowered
        ):

            timestamp_column = (
                column
            )

            break

    return {
        "filename":
            file.filename,

        "rows":
            len(
                df
            ),

        "columns":
            len(
                df.columns
            ),

        "size":
            f"{size_mb:.2f} MB",

        "status":
            "validated",

        "column_names":
            list(
                df.columns
            ),

        "validation": {
            "schema_valid":
                len(
                    df.columns
                )
                > 0,

            "missing_values":
                missing_values,

            "duplicate_records":
                duplicates,

            "numeric_features":
                numeric_features,

            "timestamp_column":
                timestamp_column,
        },
    }


# ============================================================
# Failure Simulation
# ============================================================

@app.post(
    "/api/simulate-failure"
)
def simulate_failure(
    request: FailureSimulationRequest,
):

    # Existing frontend scenario vocabulary:
    #
    # cooling
    # bearing
    # pressure
    # random
    #
    # Map these to the AI4I simulator scenarios.

    mapping = {
        "cooling":
            "cooling",

        "bearing":
            "tool_wear",

        "pressure":
            "power",

        "random":
            "random",
    }

    internal_scenario = (
        mapping[
            request.scenario
        ]
    )

    try:

        simulation = (
            failure_simulator
            .simulate(
                internal_scenario
            )
        )

        # Automatically investigate the
        # simulated machine state.

        investigation = (
            run_investigation(
                simulation[
                    "record"
                ]
            )
        )

        # Link simulation to persistent investigation.

        simulation[
            "incident_id"
        ] = (
            investigation[
                "incident_id"
            ]
        )

        # Preserve original frontend scenario name.

        simulation[
            "scenario"
        ] = (
            request.scenario
        )

        # Save latest simulation runtime state.

        app_state.set_simulation(
            simulation.copy()
        )

        # Internal engineered record is not needed
        # by the browser.

        simulation.pop(
            "record",
            None,
        )

        return simulation

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                "Failure simulation failed: "
                + str(
                    exc
                )
            ),
        ) from exc


# ============================================================
# Investigation PDF Report
# ============================================================

@app.get(
    "/api/reports/{incident_id}"
)
def report(
    incident_id: str,
):

    result = (
        app_state
        .get_investigation(
            incident_id
        )
    )

    if result is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Investigation not found."
            ),
        )

    try:

        pdf_buffer = (
            generate_investigation_pdf(
                result
            )
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                "Unable to generate "
                "investigation report: "
                + str(
                    exc
                )
            ),
        ) from exc

    filename = (
        f"RootCauseAI_"
        f"{incident_id}.pdf"
    )

    return StreamingResponse(
        pdf_buffer,

        media_type=
            "application/pdf",

        headers={
            "Content-Disposition":
                (
                    "attachment; "
                    f'filename="{filename}"'
                )
        },
    )

