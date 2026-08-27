import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame):
    """
    Create physically meaningful features for downstream
    anomaly detection and root-cause analysis.
    """

    engineered = df.copy()

    # ---------------------------------------------------------
    # 1. Temperature difference
    # ---------------------------------------------------------

    engineered["Temperature difference [K]"] = (
        engineered["Process temperature [K]"]
        - engineered["Air temperature [K]"]
    )

    # ---------------------------------------------------------
    # 2. Mechanical power estimate
    #
    # Angular velocity:
    # omega = 2*pi*rpm/60
    #
    # Power:
    # P = torque * omega
    # ---------------------------------------------------------

    angular_velocity = (
        2
        * np.pi
        * engineered["Rotational speed [rpm]"]
        / 60
    )

    engineered["Power [W]"] = (
        engineered["Torque [Nm]"]
        * angular_velocity
    )

    engineered["Power [kW]"] = (
        engineered["Power [W]"] / 1000
    )

    # ---------------------------------------------------------
    # 3. Tool-load interaction
    # ---------------------------------------------------------

    engineered["Tool wear torque interaction"] = (
        engineered["Tool wear [min]"]
        * engineered["Torque [Nm]"]
    )

    # ---------------------------------------------------------
    # 4. Failure count
    #
    # Used for analysis only — NOT a model input.
    # ---------------------------------------------------------

    failure_columns = [
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    ]

    engineered["Failure mode count"] = (
        engineered[failure_columns]
        .sum(axis=1)
    )

    # ---------------------------------------------------------
    # 5. Human-readable failure label
    #
    # Again, metadata/ground truth only.
    # ---------------------------------------------------------

    failure_names = {
        "TWF": "Tool Wear / Tool Degradation",
        "HDF": "Heat Dissipation / Cooling Failure",
        "PWF": "Power System Failure",
        "OSF": "Mechanical Overstrain",
        "RNF": "Random / Unclassified Failure",
    }

    def get_failure_modes(row):
        modes = [
            name
            for code, name in failure_names.items()
            if row[code] == 1
        ]

        return " | ".join(modes) if modes else "Normal"

    engineered["Failure modes"] = engineered.apply(
        get_failure_modes,
        axis=1,
    )

    return engineered