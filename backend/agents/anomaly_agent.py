from backend.agents.base import BaseAgent
from backend.core.anomaly.detector import (
    load_detector,
)


class AnomalyAgent(BaseAgent):

    def __init__(self):

        super().__init__(
            name="Anomaly Agent",
            question="What happened?",
        )

        self.detector = load_detector()

    def run(self, record):

        try:

            result = self.detector.detect(
                record
            )

            if result["is_anomaly"]:

                message = (
                    f"Anomalous operational behaviour detected. "
                    f"Primary deviation: "
                    f"{result['dominant_parameter']['feature']}."
                )

            else:

                message = (
                    "No strong global anomaly detected, "
                    "but investigation will continue using "
                    "historical and contextual evidence."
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