from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str


class AssetResponse(BaseModel):
    id: str
    name: str


class AnomalyResponse(BaseModel):
    parameter: str
    previous_value: float
    current_value: float
    anomaly_score: float


class CauseResponse(BaseModel):
    name: str
    confidence: float


class EvidenceResponse(BaseModel):
    feature: str
    description: str
    importance: float
    type: Optional[str] = None
    change: Optional[str] = None


class XAIContributionResponse(BaseModel):
    feature: str
    contribution: float


class RecommendationResponse(BaseModel):
    priority: Literal[
        "critical",
        "high",
        "medium",
        "low",
    ]

    action: str
    reason: str

    expected_impact: Optional[str] = None
    status: Optional[str] = None


class AgentResultResponse(BaseModel):
    name: str

    status: Literal[
        "waiting",
        "analyzing",
        "completed",
        "failed",
    ]

    question: Optional[str] = None
    result: Optional[str] = None


class InvestigationResponse(BaseModel):
    incident_id: str
    status: str

    severity: Literal[
        "critical",
        "high",
        "medium",
        "low",
    ]

    asset: AssetResponse
    anomaly: AnomalyResponse

    root_cause: CauseResponse

    alternative_causes: List[
        CauseResponse
    ] = Field(
        default_factory=list
    )

    evidence: List[
        EvidenceResponse
    ] = Field(
        default_factory=list
    )

    xai: List[
        XAIContributionResponse
    ] = Field(
        default_factory=list
    )

    recommendations: List[
        RecommendationResponse
    ] = Field(
        default_factory=list
    )

    agents: List[
        AgentResultResponse
    ] = Field(
        default_factory=list
    )

    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class DashboardResponse(BaseModel):
    operational_health: float
    active_anomalies: int
    critical_issues: int
    assets_monitored: int


class DatasetValidationResponse(BaseModel):
    schema_valid: bool
    missing_values: int
    duplicate_records: int
    numeric_features: int
    timestamp_column: str


class DatasetSummaryResponse(BaseModel):
    filename: str
    rows: int
    columns: int
    size: str
    status: str
    column_names: List[str]
    validation: DatasetValidationResponse


class InvestigateRequest(BaseModel):
    incident_id: str


class FailureSimulationRequest(BaseModel):
    scenario: Literal[
        "cooling",
        "bearing",
        "pressure",
        "random",
    ]


class SimulationParameterResponse(BaseModel):
    name: str
    unit: str
    previous: float
    current: float


class FailureSimulationResponse(BaseModel):
    scenario: str
    asset: AssetResponse
    parameters: List[
        SimulationParameterResponse
    ]


class ErrorResponse(BaseModel):
    detail: str


class GenericResponse(BaseModel):
    data: Dict[str, Any]