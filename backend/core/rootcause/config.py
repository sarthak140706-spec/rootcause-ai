from backend.core.history.config import (
    FAILURE_CLASSES,
    FEATURES,
)


# Weight given to each intelligence source.
#
# Historical pattern similarity is important,
# but it must not completely dominate the decision.

WEIGHTS = {
    "historical": 0.80,
    "rules": 0.00,
    "anomaly": 0.20,
}


MIN_CONFIDENCE_FOR_PRIMARY = 0.35

LOW_CONFIDENCE_THRESHOLD = 0.45


ROOT_CAUSE_NAMES = FAILURE_CLASSES


ROOT_CAUSE_DESCRIPTIONS = {
    "TWF": (
        "Tool wear or tool degradation is likely influencing "
        "machine performance."
    ),

    "HDF": (
        "Heat dissipation or cooling conditions appear abnormal."
    ),

    "PWF": (
        "Operating torque and rotational speed suggest an "
        "abnormal power-demand condition."
    ),

    "OSF": (
        "Mechanical load and tool wear indicate possible "
        "overstrain."
    ),

    "RNF": (
        "The incident does not strongly match a deterministic "
        "failure pattern and may represent an unclassified event."
    ),
}