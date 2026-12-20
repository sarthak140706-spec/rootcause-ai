
"""
Sprint 3.1: Dataset-rule-based intervention definitions.

Research-only module.
These rules reproduce documented AI4I dataset failure conditions.
They are not certified industrial safety limits or physical laws.
"""

from typing import Any, Dict


# ---------------------------------------------------------
# Dataset failure thresholds
# ---------------------------------------------------------

HDF_TEMPERATURE_DIFFERENTIAL_K = 8.6
HDF_MIN_ROTATIONAL_SPEED_RPM = 1380.0

PWF_MIN_POWER_W = 3500.0
PWF_MAX_POWER_W = 9000.0

OSF_TOOL_WEAR_TORQUE_THRESHOLDS = {
    "L": 11000.0,
    "M": 12000.0,
    "H": 13000.0,
}

TWF_MIN_FAILURE_THRESHOLD_MIN = 200.0
TWF_MAX_FAILURE_THRESHOLD_MIN = 240.0


# ---------------------------------------------------------
# Fault definitions
# ---------------------------------------------------------

FAULT_CODES = ("HDF", "PWF", "TWF", "OSF")

SUPPORTED_INTERVENTIONS = {
    "HDF": {
        "name": "Thermal differential restoration",
        "target_variable": "Process temperature [K]",
        "description": (
            "Simulated adjustment of process temperature "
            "to reverse the dataset-defined HDF condition."
        ),
    },
    "PWF": {
        "name": "Power envelope restoration",
        "target_variable": "Rotational speed [rpm]",
        "description": (
            "Simulated adjustment of rotational speed "
            "to bring calculated mechanical power "
            "within the dataset-defined permitted envelope."
        ),
    },
    "TWF": {
        "name": "Tool replacement",
        "target_variable": "Tool wear [min]",
        "description": (
            "Simulated tool replacement represented "
            "by resetting the tool-wear state."
        ),
    },
    "OSF": {
        "name": "Mechanical load reduction",
        "target_variable": "Torque [Nm]",
        "description": (
            "Simulated torque reduction to reverse "
            "the dataset-defined OSF condition."
        ),
    },
}


# ---------------------------------------------------------
# Derived mechanical power
# ---------------------------------------------------------

def calculate_mechanical_power_w(
    rotational_speed_rpm: float,
    torque_nm: float,
) -> float:
    """
    Calculate mechanical power using:

        P = torque * angular_velocity

    Returns power in watts.
    """

    return (
        float(torque_nm)
        * 2.0
        * 3.141592653589793
        * float(rotational_speed_rpm)
        / 60.0
    )


# ---------------------------------------------------------
# Individual fault-condition evaluators
# ---------------------------------------------------------

def evaluate_hdf_condition(record: Dict[str, Any]) -> bool:
    """
    AI4I HDF condition:

        (Process temperature - Air temperature) < 8.6
        AND rotational speed < 1380
    """

    temperature_difference = (
        float(record["Process temperature [K]"])
        - float(record["Air temperature [K]"])
    )

    rotational_speed = float(
        record["Rotational speed [rpm]"]
    )

    return (
        temperature_difference
        < HDF_TEMPERATURE_DIFFERENTIAL_K
        and rotational_speed
        < HDF_MIN_ROTATIONAL_SPEED_RPM
    )


def evaluate_pwf_condition(record: Dict[str, Any]) -> bool:
    """
    AI4I PWF condition:

        Mechanical power < 3500 W
        OR mechanical power > 9000 W
    """

    power_w = calculate_mechanical_power_w(
        record["Rotational speed [rpm]"],
        record["Torque [Nm]"],
    )

    return (
        power_w < PWF_MIN_POWER_W
        or power_w > PWF_MAX_POWER_W
    )


def evaluate_osf_condition(record: Dict[str, Any]) -> bool:
    """
    AI4I OSF condition:

        Tool wear * torque > threshold

    Threshold depends on product type.
    """

    product_type = str(record["Type"]).strip().upper()

    if product_type not in OSF_TOOL_WEAR_TORQUE_THRESHOLDS:
        raise ValueError(
            f"Unsupported product type: {product_type}"
        )

    interaction = (
        float(record["Tool wear [min]"])
        * float(record["Torque [Nm]"])
    )

    threshold = OSF_TOOL_WEAR_TORQUE_THRESHOLDS[
        product_type
    ]

    return interaction > threshold


def evaluate_twf_wear_state(record: Dict[str, Any]) -> bool:
    """
    Returns whether the wear state has reached
    the lower bound of the dataset's TWF threshold range.

    This is NOT a complete reconstruction of the original
    stochastic TWF event-generation process.
    """

    tool_wear = float(record["Tool wear [min]"])

    return (
        tool_wear >= TWF_MIN_FAILURE_THRESHOLD_MIN
    )


# ---------------------------------------------------------
# Unified fault-condition evaluator
# ---------------------------------------------------------

def evaluate_fault_conditions(
    record: Dict[str, Any],
) -> Dict[str, bool]:
    """
    Evaluate all four supported fault conditions.

    TWF is reported separately as a wear-state indicator,
    not as proof that the original stochastic TWF event
    occurred.
    """

    return {
        "HDF": evaluate_hdf_condition(record),
        "PWF": evaluate_pwf_condition(record),
        "TWF_WEAR_THRESHOLD_REACHED": (
            evaluate_twf_wear_state(record)
        ),
        "OSF": evaluate_osf_condition(record),
    }
