from backend.agents.base import BaseAgent
from backend.core.rootcause.engine import (
    load_root_cause_engine,
)


class RootCauseAgent(BaseAgent):

    def __init__(self):

        super().__init__(
            name="Root-Cause Agent",
            question="Why did it happen?",
        )

        self.engine = (
            load_root_cause_engine()
        )

    def run(self, record):

        try:

            result = self.engine.investigate(
                record
            )

            root = result[
                "root_cause"
            ]

            message = (
                f"{root['name']} identified as the "
                f"leading root cause with "
                f"{root['confidence_percent']:.2f}% confidence."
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