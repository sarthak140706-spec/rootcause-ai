import numpy as np
import pandas as pd

from backend.core.history.config import (
    PROCESSED_DATA_PATH,
)

from backend.core.rootcause.engine import (
    load_root_cause_engine,
)

from backend.core.simulation.config import (
    SCENARIOS,
)


DISPLAY_PARAMETERS = [
    (
        "Air temperature [K]",
        "K",
    ),

    (
        "Process temperature [K]",
        "K",
    ),

    (
        "Rotational speed [rpm]",
        "rpm",
    ),

    (
        "Torque [Nm]",
        "Nm",
    ),

    (
        "Tool wear [min]",
        "min",
    ),
]


FAILURE_COLUMNS = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


class FailureSimulator:

    def __init__(
        self,
        random_state=42,
    ):

        # -----------------------------------------------------
        # Dataset
        # -----------------------------------------------------

        self.df = pd.read_csv(
            PROCESSED_DATA_PATH
        )

        # -----------------------------------------------------
        # Actual RootCause AI diagnosis engine
        # -----------------------------------------------------

        self.rootcause_engine = (
            load_root_cause_engine()
        )

        # -----------------------------------------------------
        # Reproducible simulation randomness
        # -----------------------------------------------------

        self.rng = (
            np.random.default_rng(
                random_state
            )
        )

        # Cache selected representative prototypes
        # so we don't repeatedly search every record.
        self.prototype_cache = {}

    # ---------------------------------------------------------
    # Find best representative failure record
    # ---------------------------------------------------------

    def _select_failure_record(
        self,
        failure_code,
    ):

        # Return cached prototype if it has already
        # been identified.
        if (
            failure_code
            in self.prototype_cache
        ):

            return (
                self.prototype_cache[
                    failure_code
                ]
                .copy()
            )

        candidates = self.df[
            self.df[
                failure_code
            ]
            == 1
        ].copy()

        if candidates.empty:

            raise ValueError(
                f"No records available "
                f"for failure code "
                f"{failure_code}."
            )

        # -----------------------------------------------------
        # Prefer pure / single-label failure records
        # -----------------------------------------------------

        candidates[
            "simulation_failure_count"
        ] = (
            candidates[
                FAILURE_COLUMNS
            ]
            .sum(axis=1)
        )

        pure_candidates = (
            candidates[
                candidates[
                    "simulation_failure_count"
                ]
                == 1
            ]
            .copy()
        )

        if not pure_candidates.empty:

            candidates = (
                pure_candidates
            )

        # -----------------------------------------------------
        # Find the record our REAL RootCause Engine
        # classifies correctly with the highest confidence.
        # -----------------------------------------------------

        best_row = None
        best_confidence = -1.0

        for _, row in (
            candidates.iterrows()
        ):

            record = (
                row.to_dict()
            )

            try:

                diagnosis = (
                    self.rootcause_engine
                    .investigate(
                        record
                    )
                )

            except Exception:

                continue

            predicted_code = (
                diagnosis[
                    "root_cause"
                ][
                    "code"
                ]
            )

            confidence = float(
                diagnosis[
                    "root_cause"
                ][
                    "confidence"
                ]
            )

            if (
                predicted_code
                == failure_code
                and
                confidence
                > best_confidence
            ):

                best_confidence = (
                    confidence
                )

                best_row = (
                    row.copy()
                )

        # -----------------------------------------------------
        # Fallback
        # -----------------------------------------------------

        if best_row is None:

            best_row = (
                candidates
                .iloc[0]
                .copy()
            )

        # Remove temporary column if present.
        if (
            "simulation_failure_count"
            in best_row.index
        ):

            best_row = (
                best_row.drop(
                    labels=[
                        "simulation_failure_count"
                    ]
                )
            )

        self.prototype_cache[
            failure_code
        ] = (
            best_row.copy()
        )

        return best_row

    # ---------------------------------------------------------
    # Small controlled perturbation
    # ---------------------------------------------------------

    def _perturb(
        self,
        value,
        scale=0.002,
    ):

        noise = (
            self.rng.normal(
                loc=0.0,
                scale=scale,
            )
        )

        return float(
            value
            * (
                1.0 + noise
            )
        )

    # ---------------------------------------------------------
    # Recalculate engineered features
    # ---------------------------------------------------------

    @staticmethod
    def _recalculate_features(
        record,
    ):

        air_temperature = float(
            record[
                "Air temperature [K]"
            ]
        )

        process_temperature = float(
            record[
                "Process temperature [K]"
            ]
        )

        rpm = float(
            record[
                "Rotational speed [rpm]"
            ]
        )

        torque = float(
            record[
                "Torque [Nm]"
            ]
        )

        tool_wear = float(
            record[
                "Tool wear [min]"
            ]
        )

        # ---------------------------------------------
        # Temperature Difference
        # ---------------------------------------------

        record[
            "Temperature difference [K]"
        ] = (
            process_temperature
            - air_temperature
        )

        # ---------------------------------------------
        # Mechanical Power
        #
        # P = Torque × Angular Velocity
        # ---------------------------------------------

        angular_velocity = (
            2
            * np.pi
            * rpm
            / 60
        )

        power_w = (
            torque
            * angular_velocity
        )

        record[
            "Power [W]"
        ] = power_w

        record[
            "Power [kW]"
        ] = (
            power_w / 1000
        )

        # ---------------------------------------------
        # Tool Wear / Torque interaction
        # ---------------------------------------------

        record[
            "Tool wear torque interaction"
        ] = (
            tool_wear
            * torque
        )

        return record

    # ---------------------------------------------------------
    # Simulate one failure
    # ---------------------------------------------------------

    def simulate(
        self,
        scenario,
    ):

        if scenario not in SCENARIOS:

            raise ValueError(
                f"Unknown scenario: "
                f"{scenario}. "
                f"Available scenarios: "
                f"{list(SCENARIOS.keys())}"
            )

        config = (
            SCENARIOS[
                scenario
            ]
        )

        failure_code = (
            config[
                "failure_code"
            ]
        )

        # -----------------------------------------------------
        # Retrieve representative historical prototype
        # -----------------------------------------------------

        source = (
            self._select_failure_record(
                failure_code
            )
        )

        simulated = (
            source.copy()
        )

        # -----------------------------------------------------
        # Apply very small perturbation
        # -----------------------------------------------------

        for feature, _ in (
            DISPLAY_PARAMETERS
        ):

            simulated[
                feature
            ] = (
                self._perturb(
                    float(
                        source[
                            feature
                        ]
                    )
                )
            )

        # -----------------------------------------------------
        # Physical limits
        # -----------------------------------------------------

        simulated[
            "Air temperature [K]"
        ] = max(
            1.0,
            float(
                simulated[
                    "Air temperature [K]"
                ]
            ),
        )

        simulated[
            "Process temperature [K]"
        ] = max(
            1.0,
            float(
                simulated[
                    "Process temperature [K]"
                ]
            ),
        )

        simulated[
            "Rotational speed [rpm]"
        ] = max(
            1.0,
            float(
                simulated[
                    "Rotational speed [rpm]"
                ]
            ),
        )

        simulated[
            "Torque [Nm]"
        ] = max(
            0.0,
            float(
                simulated[
                    "Torque [Nm]"
                ]
            ),
        )

        simulated[
            "Tool wear [min]"
        ] = max(
            0.0,
            float(
                simulated[
                    "Tool wear [min]"
                ]
            ),
        )

        # -----------------------------------------------------
        # Recalculate ALL engineered features
        # -----------------------------------------------------

        simulated_dict = (
            self._recalculate_features(
                simulated.to_dict()
            )
        )

        # -----------------------------------------------------
        # Display parameter changes
        # -----------------------------------------------------

        parameters = []

        for feature, unit in (
            DISPLAY_PARAMETERS
        ):

            parameters.append(
                {
                    "name":
                        feature,

                    "unit":
                        unit,

                    "previous":
                        round(
                            float(
                                source[
                                    feature
                                ]
                            ),
                            2,
                        ),

                    "current":
                        round(
                            float(
                                simulated_dict[
                                    feature
                                ]
                            ),
                            2,
                        ),
                }
            )

        # -----------------------------------------------------
        # Demo asset identifier
        # -----------------------------------------------------

        asset_id = (
            f"MC-"
            f"{int(source['UDI']):05d}"
        )

        # -----------------------------------------------------
        # Final simulation result
        # -----------------------------------------------------

        return {
            "scenario":
                scenario,

            "scenario_name":
                config[
                    "name"
                ],

            "description":
                config[
                    "description"
                ],

            "expected_failure_code":
                failure_code,

            "deterministic":
                config[
                    "deterministic"
                ],

            "asset": {
                "id":
                    asset_id,

                "name":
                    f"Machine {asset_id}",
            },

            "parameters":
                parameters,

            "record":
                simulated_dict,
        }


def load_failure_simulator():

    return FailureSimulator()