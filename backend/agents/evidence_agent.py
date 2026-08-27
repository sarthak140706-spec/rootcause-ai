from backend.agents.base import BaseAgent
from backend.core.evidence.engine import (
    load_evidence_engine,
)


class EvidenceAgent(BaseAgent):

    def __init__(self):

        super().__init__(
            name="Evidence Agent",
            question="What changed and what evidence supports it?",
        )

        self.engine = load_evidence_engine()

    def run(self, record):

        try:

            result = self.engine.investigate(
                record
            )

            evidence_count = len(
                result["evidence"]
            )

            message = (
                f"{evidence_count} significant evidence items "
                f"identified around "
                f"{result['dominant_parameter']}."
            )

            return self.response(
                status="completed",
                result=message,
                data=result,
            )

        except Exception as exc:

            return self.response(
                status="failed",
                result=str(exc),
            )