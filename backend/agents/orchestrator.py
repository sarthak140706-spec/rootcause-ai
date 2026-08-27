from datetime import datetime
import uuid

from backend.agents.anomaly_agent import (
    AnomalyAgent,
)

from backend.agents.evidence_agent import (
    EvidenceAgent,
)

from backend.agents.historical_agent import (
    HistoricalAgent,
)

from backend.agents.rootcause_agent import (
    RootCauseAgent,
)

from backend.agents.xai_agent import (
    XAIAgent,
)

from backend.agents.recommendation_agent import (
    RecommendationAgent,
)


class InvestigationOrchestrator:

    def __init__(self):

        self.anomaly_agent = (
            AnomalyAgent()
        )

        self.evidence_agent = (
            EvidenceAgent()
        )

        self.historical_agent = (
            HistoricalAgent()
        )

        self.rootcause_agent = (
            RootCauseAgent()
        )

        self.xai_agent = (
            XAIAgent()
        )

        self.recommendation_agent = (
            RecommendationAgent()
        )

    def investigate(
        self,
        record,
        incident_id=None,
    ):

        if incident_id is None:

            incident_id = (
                "RC-"
                + uuid.uuid4()
                .hex[:6]
                .upper()
            )

        started_at = (
            datetime.now()
            .isoformat(
                timespec="seconds"
            )
        )

        agents = []

        # -----------------------------------------------------
        # 1. Anomaly Agent
        # -----------------------------------------------------

        anomaly_result = (
            self.anomaly_agent
            .run(
                record
            )
        )

        agents.append(
            anomaly_result
        )

        # -----------------------------------------------------
        # 2. Evidence Agent
        # -----------------------------------------------------

        evidence_result = (
            self.evidence_agent
            .run(
                record
            )
        )

        agents.append(
            evidence_result
        )

        # -----------------------------------------------------
        # 3. Historical Agent
        # -----------------------------------------------------

        historical_result = (
            self.historical_agent
            .run(
                record
            )
        )

        agents.append(
            historical_result
        )

        # -----------------------------------------------------
        # 4. Root-Cause Agent
        # -----------------------------------------------------

        rootcause_result = (
            self.rootcause_agent
            .run(
                record
            )
        )

        agents.append(
            rootcause_result
        )

        # Stop if core diagnosis failed.

        if (
            rootcause_result[
                "status"
            ]
            == "failed"
        ):

            completed_at = (
                datetime.now()
                .isoformat(
                    timespec="seconds"
                )
            )

            return {
                "incident_id":
                    incident_id,

                "status":
                    "failed",

                "started_at":
                    started_at,

                "completed_at":
                    completed_at,

                "agents":
                    agents,
            }

        # -----------------------------------------------------
        # 5. XAI Agent
        # -----------------------------------------------------

        xai_result = (
            self.xai_agent
            .run(
                record
            )
        )

        agents.append(
            xai_result
        )

        # -----------------------------------------------------
        # 6. Recommendation Agent
        # -----------------------------------------------------

        recommendation_result = (
            self.recommendation_agent
            .run(
                rootcause_result[
                    "data"
                ]
            )
        )

        agents.append(
            recommendation_result
        )

        completed_at = (
            datetime.now()
            .isoformat(
                timespec="seconds"
            )
        )

        # -----------------------------------------------------
        # Build complete investigation package
        # -----------------------------------------------------

        root_data = (
            rootcause_result[
                "data"
            ]
        )

        xai_data = (
            xai_result.get(
                "data",
                {},
            )
        )

        return {
            "incident_id":
                incident_id,

            "status":
                "completed",

            "started_at":
                started_at,

            "completed_at":
                completed_at,

            "diagnostic_status":
                root_data.get(
                    "diagnostic_status"
                ),

            "root_cause":
                root_data.get(
                    "root_cause"
                ),

            "alternative_causes":
                root_data.get(
                    "alternative_causes",
                    [],
                ),

            "evidence":
                root_data.get(
                    "evidence",
                    [],
                ),

            "xai":
                xai_data.get(
                    "feature_contributions",
                    [],
                ),

            "recommendation_preview":
                recommendation_result.get(
                    "data",
                    {},
                ),

            "agents":
                agents,
        }


def load_orchestrator():

    return InvestigationOrchestrator()