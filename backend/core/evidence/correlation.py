import pandas as pd

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    NUMERIC_FEATURES,
)


class CorrelationEngine:

    def __init__(self):

        self.df = pd.read_csv(
            PROCESSED_DATA_PATH
        )

        self.correlation_matrix = (
            self.df[NUMERIC_FEATURES]
            .corr(method="spearman")
        )

    def related_features(
        self,
        target_feature: str,
        top_n: int = 5,
    ):

        if target_feature not in self.correlation_matrix.columns:
            return []

        correlations = (
            self.correlation_matrix[target_feature]
            .drop(target_feature)
            .sort_values(
                key=lambda x: x.abs(),
                ascending=False,
            )
        )

        results = []

        for feature, value in correlations.head(top_n).items():

            results.append(
                {
                    "feature": feature,
                    "correlation": round(
                        float(value),
                        4,
                    ),
                    "strength": self._strength(
                        abs(value)
                    ),
                    "direction": (
                        "positive"
                        if value >= 0
                        else "negative"
                    ),
                }
            )

        return results

    @staticmethod
    def _strength(value):

        if value >= 0.7:
            return "strong"

        if value >= 0.4:
            return "moderate"

        if value >= 0.2:
            return "weak"

        return "very weak"