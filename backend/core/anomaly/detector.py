import joblib
import numpy as np
import pandas as pd

from backend.core.anomaly.config import (
    MODEL_PATH,
    SCALER_PATH,
    STATS_PATH,
    METADATA_PATH,
    NUMERIC_FEATURES,
)


TYPE_MAPPING = {
    "L": 0,
    "M": 1,
    "H": 2,
}


class AnomalyDetector:

    def __init__(self):

        self.model = joblib.load(
            MODEL_PATH
        )

        self.scaler = joblib.load(
            SCALER_PATH
        )

        self.statistics = joblib.load(
            STATS_PATH
        )

        self.metadata = joblib.load(
            METADATA_PATH
        )

        self.threshold = self.metadata[
            "threshold"
        ]

    # ---------------------------------------------------------
    # Feature preparation
    # ---------------------------------------------------------

    def _prepare_record(
        self,
        record: dict
    ):

        row = {
            feature: float(record[feature])
            for feature in NUMERIC_FEATURES
        }

        product_type = str(
            record.get("Type", "M")
        ).upper()

        row["Type_encoded"] = (
            TYPE_MAPPING.get(
                product_type,
                1
            )
        )

        return pd.DataFrame(
            [row]
        )

    # ---------------------------------------------------------
    # Robust deviation
    # ---------------------------------------------------------

    def _feature_deviations(
        self,
        record: dict
    ):

        deviations = []

        for feature in NUMERIC_FEATURES:

            value = float(
                record[feature]
            )

            stats = self.statistics[
                feature
            ]

            median = stats["median"]
            mad = stats["mad"]

            # Robust Z-score
            #
            # 0.6745 converts MAD into a scale
            # comparable with standard deviation.

            robust_z = (
                0.6745
                * (value - median)
                / mad
            )

            deviations.append(
                {
                    "feature": feature,
                    "value": value,
                    "baseline": median,
                    "robust_z": float(
                        robust_z
                    ),
                    "absolute_deviation": float(
                        abs(robust_z)
                    ),
                }
            )

        deviations.sort(
            key=lambda item:
            item["absolute_deviation"],
            reverse=True
        )

        return deviations

    # ---------------------------------------------------------
    # Score normalization
    # ---------------------------------------------------------

    def _normalize_score(
        self,
        raw_score: float
    ):

        min_score = self.metadata[
            "normal_score_min"
        ]

        threshold = self.threshold

        if raw_score <= min_score:
            return 0.0

        # Threshold corresponds approximately
        # to anomaly score 0.70.

        if raw_score <= threshold:

            denominator = (
                threshold - min_score
            )

            if denominator <= 0:
                return 0.0

            normalized = (
                0.70
                * (
                    raw_score - min_score
                )
                / denominator
            )

        else:

            # Scores beyond the normal threshold
            # move toward 1.0.

            excess = (
                raw_score - threshold
            )

            normalized = (
                0.70
                + min(
                    0.30,
                    excess * 4
                )
            )

        return float(
            np.clip(
                normalized,
                0,
                1
            )
        )

    # ---------------------------------------------------------
    # Severity
    # ---------------------------------------------------------

    @staticmethod
    def _severity(
        score: float
    ):

        if score >= 0.90:
            return "critical"

        if score >= 0.80:
            return "high"

        if score >= 0.70:
            return "medium"

        return "low"

    # ---------------------------------------------------------
    # Main detection
    # ---------------------------------------------------------

    def detect(
        self,
        record: dict
    ):

        X = self._prepare_record(
            record
        )

        X_scaled = self.scaler.transform(
            X
        )

        raw_score = float(
            -self.model.score_samples(
                X_scaled
            )[0]
        )

        anomaly_score = (
            self._normalize_score(
                raw_score
            )
        )

        is_anomaly = (
            raw_score
            > self.threshold
        )

        deviations = (
            self._feature_deviations(
                record
            )
        )

        dominant = deviations[0]

        severity = self._severity(
            anomaly_score
        )

        return {
            "is_anomaly": bool(
                is_anomaly
            ),

            "anomaly_score": round(
                anomaly_score,
                4
            ),

            "raw_score": round(
                raw_score,
                6
            ),

            "threshold": round(
                self.threshold,
                6
            ),

            "severity": severity,

            "dominant_parameter": {
                "feature": dominant[
                    "feature"
                ],

                "current_value": round(
                    dominant["value"],
                    4
                ),

                "baseline_value": round(
                    dominant["baseline"],
                    4
                ),

                "robust_z": round(
                    dominant["robust_z"],
                    4
                ),
            },

            "feature_deviations":
                deviations,
        }


def load_detector():
    return AnomalyDetector()