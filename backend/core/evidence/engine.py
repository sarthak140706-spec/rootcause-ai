from backend.core.anomaly.detector import (
    load_detector,
)

from backend.core.evidence.correlation import (
    CorrelationEngine,
)

from backend.core.evidence.historical import (
    HistoricalEvidenceEngine,
)


class EvidenceEngine:

    def __init__(self):

        self.detector = load_detector()

        self.correlation_engine = (
            CorrelationEngine()
        )

        self.historical_engine = (
            HistoricalEvidenceEngine()
        )

    def investigate(
        self,
        record: dict,
    ):

        anomaly = self.detector.detect(
            record
        )

        dominant_feature = (
            anomaly[
                "dominant_parameter"
            ]["feature"]
        )

        correlations = (
            self.correlation_engine
            .related_features(
                dominant_feature
            )
        )

        historical = (
            self.historical_engine
            .find_similar(
                record
            )
        )

        evidence = []

        # ---------------------------------------------
        # Feature deviation evidence
        # ---------------------------------------------

        for deviation in anomaly[
            "feature_deviations"
        ][:5]:

            magnitude = deviation[
                "absolute_deviation"
            ]

            if magnitude < 1.5:
                continue

            direction = (
                "above"
                if deviation["robust_z"] > 0
                else "below"
            )

            evidence.append(
                {
                    "type": "deviation",
                    "feature": deviation[
                        "feature"
                    ],
                    "importance": round(
                        min(
                            magnitude / 5,
                            1.0,
                        ),
                        4,
                    ),
                    "description": (
                        f"{deviation['feature']} is "
                        f"{magnitude:.2f} robust deviations "
                        f"{direction} its normal baseline."
                    ),
                }
            )

        # ---------------------------------------------
        # Correlation evidence
        # ---------------------------------------------

        for item in correlations:

            if abs(
                item["correlation"]
            ) < 0.4:
                continue

            evidence.append(
                {
                    "type": "correlation",
                    "feature": item[
                        "feature"
                    ],
                    "importance": round(
                        abs(
                            item[
                                "correlation"
                            ]
                        ),
                        4,
                    ),
                    "description": (
                        f"{item['feature']} has a "
                        f"{item['strength']} "
                        f"{item['direction']} association "
                        f"with {dominant_feature} "
                        f"(ρ={item['correlation']})."
                    ),
                }
            )

        # ---------------------------------------------
        # Historical evidence
        # ---------------------------------------------

        ratio = historical[
            "historical_failure_ratio"
        ]

        if ratio > 0:

            evidence.append(
                {
                    "type": "historical",
                    "feature":
                        "Historical similarity",
                    "importance": round(
                        ratio,
                        4,
                    ),
                    "description": (
                        f"{ratio * 100:.1f}% of the "
                        f"{historical['neighbors_checked']} "
                        "most similar historical records "
                        "were machine failures."
                    ),
                }
            )

        evidence.sort(
            key=lambda item:
            item["importance"],
            reverse=True,
        )

        return {
            "anomaly": anomaly,
            "dominant_parameter":
                dominant_feature,
            "correlations":
                correlations,
            "historical":
                historical,
            "evidence":
                evidence,
        }


def load_evidence_engine():
    return EvidenceEngine()