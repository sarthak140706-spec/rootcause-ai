from copy import deepcopy

from backend.core.recommendations.config import (
    RECOMMENDATION_LIBRARY,
    SEVERITY_ORDER,
)


class RecommendationEngine:

    def _adjust_severity(
        self,
        base_severity,
        confidence,
        anomaly_score,
    ):

        severity = base_severity

        # Very strong anomaly can increase urgency.
        if anomaly_score >= 0.80:

            if severity == "medium":
                severity = "high"

            elif severity == "high":
                severity = "critical"

        # Low diagnostic confidence should not create
        # false certainty. Instead, retain safety urgency
        # while recommending verification.
        return severity

    def generate(
        self,
        investigation,
    ):

        root_cause = investigation.get(
            "root_cause",
            {},
        )

        code = root_cause.get(
            "code"
        )

        confidence = float(
            root_cause.get(
                "confidence",
                0,
            )
        )

        anomaly = investigation.get(
            "anomaly",
            {},
        )

        anomaly_score = float(
            anomaly.get(
                "anomaly_score",
                0,
            )
        )

        if code not in RECOMMENDATION_LIBRARY:

            return {
                "severity": "medium",

                "root_cause_code":
                    code,

                "root_cause":
                    root_cause.get(
                        "name",
                        "Unknown",
                    ),

                "recommendations": [
                    {
                        "priority": "high",

                        "action":
                            "Escalate the incident for manual "
                            "engineering investigation.",

                        "reason":
                            "No validated recommendation policy "
                            "exists for this diagnosis.",

                        "expected_impact":
                            "Prevents unsupported automated "
                            "maintenance decisions.",

                        "status":
                            "pending",
                    }
                ],
            }

        policy = deepcopy(
            RECOMMENDATION_LIBRARY[
                code
            ]
        )

        severity = self._adjust_severity(
            policy["severity"],
            confidence,
            anomaly_score,
        )

        recommendations = []

        # -------------------------------------------------
        # Add verification when confidence is low
        # -------------------------------------------------

        if confidence < 0.35:

            recommendations.append(
                {
                    "priority": "high",

                    "action":
                        "Verify the predicted root cause using "
                        "physical inspection before performing "
                        "major corrective action.",

                    "reason":
                        (
                            f"The leading diagnosis has only "
                            f"{confidence * 100:.2f}% confidence."
                        ),

                    "expected_impact":
                        "Reduces the risk of acting on an "
                        "uncertain automated diagnosis.",

                    "status":
                        "pending",
                }
            )

        # -------------------------------------------------
        # Add failure-specific recommendations
        # -------------------------------------------------

        for action in policy[
            "actions"
        ]:

            recommendation = deepcopy(
                action
            )

            recommendation[
                "status"
            ] = "pending"

            recommendations.append(
                recommendation
            )

        recommendations.sort(
            key=lambda item:
                SEVERITY_ORDER.get(
                    item["priority"],
                    0,
                ),
            reverse=True,
        )

        return {
            "severity":
                severity,

            "root_cause_code":
                code,

            "root_cause":
                root_cause.get(
                    "name"
                ),

            "diagnostic_confidence":
                round(
                    confidence,
                    4,
                ),

            "diagnostic_confidence_percent":
                round(
                    confidence * 100,
                    2,
                ),

            "anomaly_score":
                round(
                    anomaly_score,
                    4,
                ),

            "recommendations":
                recommendations,
        }


def load_recommendation_engine():

    return RecommendationEngine()