from backend.agents.base import BaseAgent


RECOMMENDATION_PREVIEW = {
    "TWF": (
        "Inspect the cutting/tooling component "
        "and evaluate remaining usable tool life."
    ),

    "HDF": (
        "Inspect cooling and heat-dissipation "
        "conditions before continuing operation."
    ),

    "PWF": (
        "Inspect torque, rotational speed and "
        "power-demand conditions."
    ),

    "OSF": (
        "Inspect mechanical loading and reduce "
        "operating stress until verified."
    ),

    "RNF": (
        "Escalate the incident for manual "
        "engineering inspection."
    ),
}


class RecommendationAgent(BaseAgent):

    def __init__(self):

        super().__init__(
            name="Recommendation Agent",
            question="What should be done next?",
        )

    def run(
        self,
        rootcause_result,
    ):

        try:

            root = rootcause_result[
                "root_cause"
            ]

            code = root[
                "code"
            ]

            recommendation = (
                RECOMMENDATION_PREVIEW.get(
                    code,
                    (
                        "Perform engineering inspection "
                        "before returning the asset to service."
                    ),
                )
            )

            return self.response(
                status="completed",
                result=recommendation,
                data={
                    "root_cause_code":
                        code,

                    "preview_recommendation":
                        recommendation,
                },
            )

        except Exception as exc:

            return self.response(
                status="failed",
                result=str(exc),
            )