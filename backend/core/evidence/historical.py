import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    NUMERIC_FEATURES,
)


FAILURE_NAMES = {
    "TWF": "Tool Wear / Tool Degradation",
    "HDF": "Heat Dissipation / Cooling Failure",
    "PWF": "Power System Failure",
    "OSF": "Mechanical Overstrain",
    "RNF": "Random / Unclassified Failure",
}


class HistoricalEvidenceEngine:

    def __init__(self):

        self.df = pd.read_csv(
            PROCESSED_DATA_PATH
        )

        self.features = self.df[
            NUMERIC_FEATURES
        ].copy()

        self.scaler = StandardScaler()

        self.X = self.scaler.fit_transform(
            self.features
        )

        self.neighbors = NearestNeighbors(
            metric="euclidean"
        )

        self.neighbors.fit(
            self.X
        )

    def find_similar(
        self,
        record: dict,
        n_neighbors: int = 10,
    ):

        row = pd.DataFrame(
            [{
                feature: float(record[feature])
                for feature in NUMERIC_FEATURES
            }]
        )

        scaled = self.scaler.transform(
            row
        )

        # Ask for extra neighbors because
        # the current observation may exist
        # inside the historical dataset.
        search_neighbors = min(
            n_neighbors + 5,
            len(self.df)
        )

        distances, indices = (
            self.neighbors.kneighbors(
                scaled,
                n_neighbors=search_neighbors,
            )
        )

        current_udi = record.get(
            "UDI"
        )

        matches = []

        for distance, index in zip(
            distances[0],
            indices[0],
        ):

            historical = self.df.iloc[
                int(index)
            ]

            historical_udi = int(
                historical["UDI"]
            )

            # Prevent self-comparison during
            # evaluation / historical lookup.
            if (
                current_udi is not None
                and historical_udi
                == int(current_udi)
            ):
                continue

            failure_modes = []

            for code, name in FAILURE_NAMES.items():

                if int(
                    historical[code]
                ) == 1:

                    failure_modes.append(
                        name
                    )

            matches.append(
                {
                    "udi": historical_udi,

                    "product_id": str(
                        historical[
                            "Product ID"
                        ]
                    ),

                    "distance": round(
                        float(distance),
                        4,
                    ),

                    "machine_failure": bool(
                        historical[
                            "Machine failure"
                        ]
                    ),

                    "failure_modes":
                        failure_modes,
                }
            )

            # Stop once we have enough
            # genuine historical records.
            if len(matches) >= n_neighbors:
                break

        failure_matches = [
            match
            for match in matches
            if match["machine_failure"]
        ]

        failure_ratio = (
            len(failure_matches)
            / len(matches)
            if matches
            else 0
        )

        return {
            "neighbors_checked":
                len(matches),

            "historical_failure_ratio":
                round(
                    failure_ratio,
                    4,
                ),

            "matches":
                matches,
        }