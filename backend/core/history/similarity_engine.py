import joblib
import numpy as np
import pandas as pd

from backend.core.history.config import (
    PROFILE_PATH,
    SCALER_PATH,
    FAILURE_CLASSES,
    FEATURES,
)


class HistoricalPatternEngine:

    def __init__(self):

        self.profiles = joblib.load(
            PROFILE_PATH
        )

        self.scaler = joblib.load(
            SCALER_PATH
        )

    # ---------------------------------------------------------
    # Prepare one record
    # ---------------------------------------------------------

    def _prepare_record(
        self,
        record: dict,
    ):

        row = pd.DataFrame(
            [{
                feature: float(
                    record[feature]
                )
                for feature in FEATURES
            }]
        )

        return self.scaler.transform(
            row
        )[0]

    # ---------------------------------------------------------
    # Euclidean distance from class centroid
    # ---------------------------------------------------------

    @staticmethod
    def _distance(
        vector,
        centroid,
    ):

        return float(
            np.linalg.norm(
                vector - centroid
            )
        )

    # ---------------------------------------------------------
    # Distance -> similarity
    # ---------------------------------------------------------

    @staticmethod
    def _similarity(
        distance: float
    ):

        # Smooth inverse-distance transformation.
        #
        # distance = 0     -> similarity = 1
        # larger distance  -> similarity approaches 0

        return float(
            1.0
            / (1.0 + distance)
        )

    # ---------------------------------------------------------
    # Feature-level profile deviation
    # ---------------------------------------------------------

    def _feature_match_details(
        self,
        vector,
        profile,
    ):

        details = []

        centroid = profile[
            "centroid"
        ]

        for index, feature in enumerate(
            FEATURES
        ):

            difference = abs(
                vector[index]
                - centroid[index]
            )

            similarity = (
                1.0
                / (1.0 + difference)
            )

            details.append(
                {
                    "feature":
                        feature,

                    "similarity":
                        round(
                            float(
                                similarity
                            ),
                            4,
                        ),

                    "difference":
                        round(
                            float(
                                difference
                            ),
                            4,
                        ),
                }
            )

        details.sort(
            key=lambda item:
            item["similarity"],
            reverse=True,
        )

        return details

    # ---------------------------------------------------------
    # Main pattern comparison
    # ---------------------------------------------------------

    def compare(
        self,
        record: dict,
    ):

        vector = self._prepare_record(
            record
        )

        raw_results = []

        for code, profile in self.profiles.items():

            distance = self._distance(
                vector,
                profile["centroid"],
            )

            similarity = self._similarity(
                distance
            )

            feature_matches = (
                self._feature_match_details(
                    vector,
                    profile,
                )
            )

            raw_results.append(
                {
                    "code": code,

                    "name":
                        profile["name"],

                    "historical_cases":
                        profile["count"],

                    "distance":
                        round(
                            distance,
                            4,
                        ),

                    "raw_similarity":
                        similarity,

                    "feature_matches":
                        feature_matches,
                }
            )

        # -----------------------------------------------------
        # Normalize similarities to probability-like values
        # -----------------------------------------------------

        total_similarity = sum(
            item["raw_similarity"]
            for item in raw_results
        )

        if total_similarity <= 0:
            total_similarity = 1.0

        for item in raw_results:

            normalized = (
                item["raw_similarity"]
                / total_similarity
            )

            item["similarity"] = round(
                normalized,
                4,
            )

            item["similarity_percent"] = round(
                normalized * 100,
                2,
            )

            del item[
                "raw_similarity"
            ]

        raw_results.sort(
            key=lambda item:
            item["similarity"],
            reverse=True,
        )

        primary = (
            raw_results[0]
            if raw_results
            else None
        )

        alternatives = (
            raw_results[1:]
            if len(raw_results) > 1
            else []
        )

        return {
            "primary_pattern":
                primary,

            "alternative_patterns":
                alternatives,

            "all_patterns":
                raw_results,
        }


def load_historical_pattern_engine():
    return HistoricalPatternEngine()