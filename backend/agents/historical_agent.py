from backend.agents.base import BaseAgent
from backend.core.history.similarity_engine import (
    load_historical_pattern_engine,
)


class HistoricalAgent(BaseAgent):

    def __init__(self):

        super().__init__(
            name="Historical Agent",
            question="Has a similar failure pattern occurred before?",
        )

        self.engine = (
            load_historical_pattern_engine()
        )

    def run(self, record):

        try:

            result = self.engine.compare(
                record
            )

            primary = result[
                "primary_pattern"
            ]

            if primary:

                message = (
                    f"Closest historical failure pattern: "
                    f"{primary['name']} "
                    f"({primary['similarity_percent']:.2f}% "
                    f"relative similarity)."
                )

            else:

                message = (
                    "No historical failure pattern "
                    "could be established."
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