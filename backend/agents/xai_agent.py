from backend.agents.base import BaseAgent
from backend.core.explainability.engine import (
    load_explainability_engine,
)


class XAIAgent(BaseAgent):

    def __init__(self):

        super().__init__(
            name="XAI Agent",
            question="Why should this diagnosis be trusted?",
        )

        self.engine = (
            load_explainability_engine()
        )

    def run(self, record):

        try:

            result = self.engine.explain(
                record
            )

            top_features = result[
                "top_features"
            ]

            names = [
                item["feature"]
                for item in top_features[:3]
            ]

            feature_text = (
                ", ".join(names)
                if names
                else "No dominant features"
            )

            message = (
                f"Primary explanatory signals: "
                f"{feature_text}."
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