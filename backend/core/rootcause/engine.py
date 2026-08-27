import numpy as np

from backend.core.anomaly.detector import (
    load_detector,
)

from backend.core.evidence.engine import (
    load_evidence_engine,
)

from backend.core.history.similarity_engine import (
    load_historical_pattern_engine,
)

from backend.core.rootcause.config import (
    WEIGHTS,
    ROOT_CAUSE_NAMES,
    ROOT_CAUSE_DESCRIPTIONS,
    LOW_CONFIDENCE_THRESHOLD,
)

from backend.core.rootcause.rules import (
    calculate_rule_scores,
)


class RootCauseEngine:

    def __init__(self):

        self.detector = (
            load_detector()
        )

        self.evidence_engine = (
            load_evidence_engine()
        )

        self.history_engine = (
            load_historical_pattern_engine()
        )

    # ---------------------------------------------------------
    # Convert anomaly result into generic support score
    # ---------------------------------------------------------

    @staticmethod
    def _anomaly_support(
        anomaly_score,
    ):

        return float(
            np.clip(
                anomaly_score,
                0,
                1,
            )
        )

    # ---------------------------------------------------------
    # Main root-cause investigation
    # ---------------------------------------------------------

    def investigate(
        self,
        record: dict,
    ):

        # -----------------------------------------------------
        # Sprint 3
        # -----------------------------------------------------

        anomaly = self.detector.detect(
            record
        )

        # -----------------------------------------------------
        # Sprint 4
        # -----------------------------------------------------

        evidence_result = (
            self.evidence_engine
            .investigate(
                record
            )
        )

        # -----------------------------------------------------
        # Sprint 5
        # -----------------------------------------------------

        historical = (
            self.history_engine
            .compare(
                record
            )
        )

        historical_scores = {
            item["code"]:
                item["similarity"]
            for item
            in historical["all_patterns"]
        }

        # -----------------------------------------------------
        # Failure-specific rule intelligence
        # -----------------------------------------------------

        rule_result = (
            calculate_rule_scores(
                record
            )
        )

        rule_scores = (
            rule_result["scores"]
        )

        generic_anomaly_support = (
            self._anomaly_support(
                anomaly[
                    "anomaly_score"
                ]
            )
        )

        # -----------------------------------------------------
        # Combine intelligence sources
        # -----------------------------------------------------

        rankings = []

        for code, name in ROOT_CAUSE_NAMES.items():

            historical_score = (
                historical_scores.get(
                    code,
                    0,
                )
            )

            rule_score = (
                rule_scores.get(
                    code,
                    0,
                )
            )

            # Generic anomaly score is not enough
            # to identify a failure class.
            #
            # Therefore it acts as a smaller supporting factor.

            combined_score = (
                WEIGHTS[
                    "historical"
                ]
                * historical_score

                +

                WEIGHTS[
                    "rules"
                ]
                * rule_score

                +

                WEIGHTS[
                    "anomaly"
                ]
                * generic_anomaly_support
                * max(
                    historical_score,
                    rule_score,
                )
            )

            rankings.append(
                {
                    "code": code,

                    "name": name,

                    "score": float(
                        combined_score
                    ),

                    "historical_support":
                        round(
                            historical_score,
                            4,
                        ),

                    "rule_support":
                        round(
                            rule_score,
                            4,
                        ),

                    "anomaly_support":
                        round(
                            generic_anomaly_support,
                            4,
                        ),

                    "description":
                        ROOT_CAUSE_DESCRIPTIONS[
                            code
                        ],

                    "rule_evidence":
                        rule_result[
                            "evidence"
                        ].get(
                            code,
                            [],
                        ),
                }
            )

        # -----------------------------------------------------
        # Normalize root-cause scores
        # -----------------------------------------------------

        total_score = sum(
            item["score"]
            for item in rankings
        )

        if total_score <= 0:
            total_score = 1.0

        for item in rankings:

            confidence = (
                item["score"]
                / total_score
            )

            item["confidence"] = round(
                confidence,
                4,
            )

            item[
                "confidence_percent"
            ] = round(
                confidence * 100,
                2,
            )

            del item["score"]

        rankings.sort(
            key=lambda item:
            item["confidence"],
            reverse=True,
        )

        primary = rankings[0]

        alternatives = rankings[
            1:
        ]

        # -----------------------------------------------------
        # Diagnostic confidence status
        # -----------------------------------------------------

        if (
            primary["confidence"]
            < LOW_CONFIDENCE_THRESHOLD
        ):

            diagnostic_status = (
                "low_confidence"
            )

        else:

            diagnostic_status = (
                "confident"
            )

        # -----------------------------------------------------
        # Supporting evidence
        # -----------------------------------------------------

        supporting_evidence = []

        # Evidence generated by Sprint 4
        for item in evidence_result[
            "evidence"
        ][:6]:

            supporting_evidence.append(
                {
                    "type": item[
                        "type"
                    ],
                    "feature": item[
                        "feature"
                    ],
                    "description":
                        item[
                            "description"
                        ],
                    "importance":
                        item[
                            "importance"
                        ],
                }
            )

        # Add rule evidence associated with
        # the primary root cause.

        for description in primary[
            "rule_evidence"
        ]:

            supporting_evidence.append(
                {
                    "type":
                        "root_cause_rule",

                    "feature":
                        primary[
                            "name"
                        ],

                    "description":
                        description,

                    "importance":
                        primary[
                            "rule_support"
                        ],
                }
            )

        return {
            "diagnostic_status":
                diagnostic_status,

            "anomaly":
                anomaly,

            "root_cause": {
                "code":
                    primary[
                        "code"
                    ],

                "name":
                    primary[
                        "name"
                    ],

                "confidence":
                    primary[
                        "confidence"
                    ],

                "confidence_percent":
                    primary[
                        "confidence_percent"
                    ],

                "description":
                    primary[
                        "description"
                    ],
            },

            "alternative_causes": [
                {
                    "code":
                        item[
                            "code"
                        ],

                    "name":
                        item[
                            "name"
                        ],

                    "confidence":
                        item[
                            "confidence"
                        ],

                    "confidence_percent":
                        item[
                            "confidence_percent"
                        ],
                }
                for item
                in alternatives
            ],

            "rankings":
                rankings,

            "evidence":
                supporting_evidence,

            "historical":
                historical,

            "derived":
                rule_result[
                    "derived"
                ],
        }


def load_root_cause_engine():
    return RootCauseEngine()