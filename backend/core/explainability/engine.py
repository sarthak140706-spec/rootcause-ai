import numpy as np
import pandas as pd

from backend.core.rootcause.engine import (
    load_root_cause_engine,
)

from backend.core.history.config import (
    FEATURES,
    PROCESSED_DATA_PATH,
)


class ExplainabilityEngine:

    def __init__(self):

        self.root_cause_engine = (
            load_root_cause_engine()
        )

        # -----------------------------------------------------
        # Build normal operating baseline
        # -----------------------------------------------------

        df = pd.read_csv(
            PROCESSED_DATA_PATH
        )

        if "Machine failure" in df.columns:

            normal_df = df[
                df["Machine failure"] == 0
            ].copy()

        else:

            normal_df = df.copy()

        # Median is more robust than mean for industrial data.

        self.baseline = (
            normal_df[FEATURES]
            .median()
            .to_dict()
        )

        # Robust spread using MAD

        self.mad = {}

        for feature in FEATURES:

            values = (
                normal_df[feature]
                .astype(float)
            )

            median = float(
                values.median()
            )

            mad = float(
                np.median(
                    np.abs(
                        values - median
                    )
                )
            )

            if mad <= 1e-9:

                mad = float(
                    values.std()
                )

            if (
                not np.isfinite(mad)
                or mad <= 1e-9
            ):

                mad = 1.0

            self.mad[feature] = mad

    # ---------------------------------------------------------
    # Robust deviation
    # ---------------------------------------------------------

    def _robust_deviation(
        self,
        feature,
        value,
    ):

        baseline = float(
            self.baseline[
                feature
            ]
        )

        spread = float(
            self.mad[
                feature
            ]
        )

        deviation = (
            value - baseline
        ) / spread

        return float(
            deviation
        )

    # ---------------------------------------------------------
    # Direction
    # ---------------------------------------------------------

    @staticmethod
    def _direction(
        deviation,
    ):

        if deviation > 0.25:
            return "above_normal"

        if deviation < -0.25:
            return "below_normal"

        return "near_normal"

    # ---------------------------------------------------------
    # Human-readable explanation
    # ---------------------------------------------------------

    @staticmethod
    def _build_description(
        feature,
        value,
        baseline,
        deviation,
        direction,
    ):

        magnitude = abs(
            deviation
        )

        if direction == "above_normal":

            return (
                f"{feature} is above its normal "
                f"operating baseline "
                f"({value:.2f} vs {baseline:.2f}), "
                f"with a robust deviation of "
                f"{magnitude:.2f}."
            )

        if direction == "below_normal":

            return (
                f"{feature} is below its normal "
                f"operating baseline "
                f"({value:.2f} vs {baseline:.2f}), "
                f"with a robust deviation of "
                f"{magnitude:.2f}."
            )

        return (
            f"{feature} remains close to its "
            f"normal operating baseline "
            f"({value:.2f} vs {baseline:.2f})."
        )

    # ---------------------------------------------------------
    # Calculate feature contributions
    # ---------------------------------------------------------

    def _feature_contributions(
        self,
        record,
    ):

        contributions = []

        raw_importances = []

        # -----------------------------------------------------
        # First calculate deviations
        # -----------------------------------------------------

        for feature in FEATURES:

            value = float(
                record[
                    feature
                ]
            )

            baseline = float(
                self.baseline[
                    feature
                ]
            )

            deviation = (
                self._robust_deviation(
                    feature,
                    value,
                )
            )

            raw_importance = abs(
                deviation
            )

            raw_importances.append(
                raw_importance
            )

            contributions.append(
                {
                    "feature":
                        feature,

                    "value":
                        value,

                    "baseline":
                        baseline,

                    "deviation":
                        deviation,

                    "raw_importance":
                        raw_importance,
                }
            )

        # -----------------------------------------------------
        # Normalize contributions
        # -----------------------------------------------------

        total = sum(
            raw_importances
        )

        if total <= 0:

            total = 1.0

        for item in contributions:

            importance = (
                item[
                    "raw_importance"
                ]
                / total
            )

            direction = (
                self._direction(
                    item[
                        "deviation"
                    ]
                )
            )

            signed_contribution = (
                importance
                if item["deviation"] >= 0
                else -importance
            )

            item[
                "importance"
            ] = round(
                importance,
                4,
            )

            item[
                "importance_percent"
            ] = round(
                importance * 100,
                2,
            )

            item[
                "contribution"
            ] = round(
                signed_contribution,
                4,
            )

            item[
                "direction"
            ] = direction

            item[
                "description"
            ] = (
                self._build_description(
                    item["feature"],
                    item["value"],
                    item["baseline"],
                    item["deviation"],
                    direction,
                )
            )

            item[
                "deviation"
            ] = round(
                item["deviation"],
                4,
            )

            item[
                "value"
            ] = round(
                item["value"],
                4,
            )

            item[
                "baseline"
            ] = round(
                item["baseline"],
                4,
            )

            del item[
                "raw_importance"
            ]

        contributions.sort(
            key=lambda item:
            item["importance"],
            reverse=True,
        )

        return contributions

    # ---------------------------------------------------------
    # Build explanation summary
    # ---------------------------------------------------------

    @staticmethod
    def _summary(
        diagnosis,
        contributions,
    ):

        root_cause = (
            diagnosis[
                "root_cause"
            ]
        )

        important = [
            item
            for item in contributions
            if item[
                "importance"
            ] >= 0.05
        ]

        top_features = (
            important[:3]
            if important
            else contributions[:3]
        )

        feature_names = [
            item["feature"]
            for item in top_features
        ]

        if len(feature_names) == 1:

            feature_text = (
                feature_names[0]
            )

        elif len(feature_names) == 2:

            feature_text = (
                f"{feature_names[0]} and "
                f"{feature_names[1]}"
            )

        else:

            feature_text = (
                ", ".join(
                    feature_names[:-1]
                )
                + f", and {feature_names[-1]}"
            )

        return (
            f"The system identified "
            f"{root_cause['name']} as the most "
            f"probable root cause with "
            f"{root_cause['confidence_percent']:.2f}% "
            f"confidence. The strongest abnormal "
            f"signals were observed in "
            f"{feature_text}."
        )

    # ---------------------------------------------------------
    # Main explainability method
    # ---------------------------------------------------------

    def explain(
        self,
        record: dict,
    ):

        # Get the real Sprint 6 diagnosis

        diagnosis = (
            self.root_cause_engine
            .investigate(
                record
            )
        )

        # Feature-level explanation

        contributions = (
            self._feature_contributions(
                record
            )
        )

        top_features = (
            contributions[:5]
        )

        summary = (
            self._summary(
                diagnosis,
                contributions,
            )
        )

        return {
            "root_cause":
                diagnosis[
                    "root_cause"
                ],

            "diagnostic_status":
                diagnosis[
                    "diagnostic_status"
                ],

            "summary":
                summary,

            "top_features":
                top_features,

            "feature_contributions":
                contributions,

            "supporting_evidence":
                diagnosis[
                    "evidence"
                ],

            "alternative_causes":
                diagnosis[
                    "alternative_causes"
                ],
        }


def load_explainability_engine():

    return ExplainabilityEngine()