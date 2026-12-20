
"""
Sprint 3.2: Controlled Diagnostic Intervention Engine.

Research-only deterministic counterfactual simulator.

This module:
- Preserves the original machine-state dictionary.
- Applies a controlled intervention to a copy.
- Re-evaluates all supported fault conditions.
- Records cross-fault effects.
- Reports explicit verification outcomes.

IMPORTANT:
These transformations reproduce or reverse dataset-defined
conditions in a controlled simulation. They do not establish
real-world physical intervention effectiveness.
"""

from copy import deepcopy
from typing import Any, Dict
import math

from backend.core.diagnostics.interventions.intervention_definitions import (
    FAULT_CODES,
    SUPPORTED_INTERVENTIONS,
    OSF_TOOL_WEAR_TORQUE_THRESHOLDS,
    HDF_TEMPERATURE_DIFFERENTIAL_K,
    PWF_MIN_POWER_W,
    PWF_MAX_POWER_W,
    calculate_mechanical_power_w,
    evaluate_fault_conditions,
)


REQUIRED_FIELDS = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

SUPPORTED_FAULTS = tuple(FAULT_CODES)

VERIFIED = "VERIFIED"
REJECTED = "REJECTED"
INCONCLUSIVE = "INCONCLUSIVE"


def _validate_machine_state(record: Dict[str, Any]) -> None:
    """Validate the machine-state fields required by the engine."""

    if not isinstance(record, dict):
        raise TypeError("Machine state must be a dictionary.")

    missing = [
        field for field in REQUIRED_FIELDS
        if field not in record
    ]

    if missing:
        raise ValueError(
            f"Machine state is missing required fields: {missing}"
        )

    product_type = str(record["Type"]).strip().upper()

    if product_type not in OSF_TOOL_WEAR_TORQUE_THRESHOLDS:
        raise ValueError(
            f"Unsupported product type: {record['Type']}"
        )

    numeric_fields = (
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    )

    for field in numeric_fields:
        try:
            value = float(record[field])
        except (TypeError, ValueError):
            raise ValueError(
                f"{field} must be numeric."
            )

        if not math.isfinite(value):
            raise ValueError(
                f"{field} must be finite."
            )

    if float(record["Rotational speed [rpm]"]) <= 0:
        raise ValueError("Rotational speed must be positive.")

    if float(record["Torque [Nm]"]) <= 0:
        raise ValueError("Torque must be positive.")

    if float(record["Tool wear [min]"]) < 0:
        raise ValueError("Tool wear cannot be negative.")


def _apply_hdf_intervention(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Restore the dataset-defined thermal differential boundary.

    The simulated process temperature is set to:
        Air temperature + 8.6 K

    Since HDF uses a strict less-than condition, the boundary
    itself does not satisfy the HDF rule.
    """

    air_temp = float(state["Air temperature [K]"])
    original = float(state["Process temperature [K]"])

    target = air_temp + HDF_TEMPERATURE_DIFFERENTIAL_K

    state["Process temperature [K]"] = target

    return {
        "target_variable": "Process temperature [K]",
        "original_value": original,
        "new_value": target,
        "transformation": "Set thermal differential to 8.6 K",
    }


def _apply_pwf_intervention(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Adjust RPM minimally while keeping torque unchanged.

    The RPM is constrained to the mechanical power envelope.
    Boundary values are moved one representable floating-point
    step inward to avoid rounding outside the permitted limits.

    The final calculated power is independently checked.
    """

    torque = float(state["Torque [Nm]"])
    original_rpm = float(state["Rotational speed [rpm]"])

    if torque <= 0:
        raise ValueError(
            "PWF intervention requires positive torque."
        )

    factor = 2.0 * math.pi * torque / 60.0

    minimum_rpm = PWF_MIN_POWER_W / factor
    maximum_rpm = PWF_MAX_POWER_W / factor

    if minimum_rpm > maximum_rpm:
        return {
            "target_variable": "Rotational speed [rpm]",
            "original_value": original_rpm,
            "new_value": original_rpm,
            "transformation": "No feasible RPM interval",
            "feasible": False,
        }

    # Move the calculated boundaries slightly inside
    # the permitted power interval.
    safe_minimum_rpm = math.nextafter(
        minimum_rpm,
        math.inf,
    )

    safe_maximum_rpm = math.nextafter(
        maximum_rpm,
        -math.inf,
    )

    if safe_minimum_rpm > safe_maximum_rpm:
        return {
            "target_variable": "Rotational speed [rpm]",
            "original_value": original_rpm,
            "new_value": original_rpm,
            "transformation": "No representable safe RPM interval",
            "feasible": False,
        }

    new_rpm = min(
        max(original_rpm, safe_minimum_rpm),
        safe_maximum_rpm,
    )

    new_power = calculate_mechanical_power_w(
        new_rpm,
        torque,
    )

    # Independently correct any remaining floating-point
    # boundary discrepancy.
    adjustment_count = 0
    maximum_adjustments = 16

    while (
        new_power > PWF_MAX_POWER_W
        and adjustment_count < maximum_adjustments
    ):
        new_rpm = math.nextafter(new_rpm, -math.inf)

        new_power = calculate_mechanical_power_w(
            new_rpm,
            torque,
        )

        adjustment_count += 1

    while (
        new_power < PWF_MIN_POWER_W
        and adjustment_count < maximum_adjustments
    ):
        new_rpm = math.nextafter(new_rpm, math.inf)

        new_power = calculate_mechanical_power_w(
            new_rpm,
            torque,
        )

        adjustment_count += 1

    feasible = (
        PWF_MIN_POWER_W <= new_power <= PWF_MAX_POWER_W
    )

    if feasible:
        state["Rotational speed [rpm]"] = new_rpm

    return {
        "target_variable": "Rotational speed [rpm]",
        "original_value": original_rpm,
        "new_value": new_rpm if feasible else original_rpm,
        "original_power_w": calculate_mechanical_power_w(
            original_rpm,
            torque,
        ),
        "new_power_w": new_power if feasible else calculate_mechanical_power_w(
            original_rpm,
            torque,
        ),
        "feasible": feasible,
        "boundary_adjustments": adjustment_count,
        "transformation": (
            "Minimum RPM adjustment into power envelope "
            "with floating-point boundary protection"
        ),
    }


def _apply_osf_intervention(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reduce torque to the Type-specific OSF boundary.

    OSF condition:
        Tool wear * torque > Type-specific threshold

    The exact boundary is not an OSF exceedance.
    """

    product_type = str(state["Type"]).strip().upper()

    wear = float(state["Tool wear [min]"])
    original_torque = float(state["Torque [Nm]"])

    if wear <= 0:
        return {
            "target_variable": "Torque [Nm]",
            "original_value": original_torque,
            "new_value": original_torque,
            "transformation": "No positive wear state available",
            "feasible": False,
        }

    threshold = OSF_TOOL_WEAR_TORQUE_THRESHOLDS[
        product_type
    ]

    target_torque = threshold / wear

    state["Torque [Nm]"] = min(
        original_torque,
        target_torque,
    )

    return {
        "target_variable": "Torque [Nm]",
        "original_value": original_torque,
        "new_value": float(state["Torque [Nm]"]),
        "wear_torque_product": (
            wear * float(state["Torque [Nm]"])
        ),
        "osf_threshold": threshold,
        "transformation": "Minimum torque reduction to OSF boundary",
        "feasible": True,
    }


def _apply_twf_intervention(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simulate replacing the worn tool.

    This resets the simulated wear state to zero.
    It does not reverse a historical TWF event.
    """

    original_wear = float(state["Tool wear [min]"])

    state["Tool wear [min]"] = 0.0

    return {
        "target_variable": "Tool wear [min]",
        "original_value": original_wear,
        "new_value": 0.0,
        "transformation": "Simulated tool replacement",
        "replacement_state_confirmed": (
            float(state["Tool wear [min]"]) == 0.0
        ),
    }


def apply_intervention(
    machine_state: Dict[str, Any],
    fault_code: str,
) -> Dict[str, Any]:
    """
    Apply one controlled intervention and evaluate its outcome.

    Outcomes:
        VERIFIED:
            The target dataset condition is cleared, or the
            simulated TWF replacement state is confirmed.

        REJECTED:
            A previously active target condition remains active.

        INCONCLUSIVE:
            The target condition was not active initially, or
            the transformation could not be applied meaningfully.
    """

    fault_code = str(fault_code).strip().upper()

    if fault_code not in SUPPORTED_FAULTS:
        raise ValueError(
            f"Unsupported fault code: {fault_code}. "
            f"Supported: {SUPPORTED_FAULTS}"
        )

    _validate_machine_state(machine_state)

    original_state = deepcopy(machine_state)
    modified_state = deepcopy(machine_state)

    before_conditions = evaluate_fault_conditions(
        original_state
    )

    if fault_code == "HDF":
        initially_active = before_conditions["HDF"]
        intervention_details = _apply_hdf_intervention(
            modified_state
        )

    elif fault_code == "PWF":
        initially_active = before_conditions["PWF"]
        intervention_details = _apply_pwf_intervention(
            modified_state
        )

    elif fault_code == "OSF":
        initially_active = before_conditions["OSF"]
        intervention_details = _apply_osf_intervention(
            modified_state
        )

    else:
        initially_active = before_conditions[
            "TWF_WEAR_THRESHOLD_REACHED"
        ]
        intervention_details = _apply_twf_intervention(
            modified_state
        )

    after_conditions = evaluate_fault_conditions(
        modified_state
    )

    if not initially_active:
        outcome = INCONCLUSIVE
        reason = (
            "The target condition was not active before "
            "the intervention. Its removal cannot be verified."
        )

    elif intervention_details.get("feasible") is False:
        outcome = INCONCLUSIVE
        reason = (
            "A feasible intervention could not be established."
        )

    elif fault_code == "TWF":
        if intervention_details["replacement_state_confirmed"]:
            outcome = VERIFIED
            reason = (
                "Simulated tool replacement state confirmed. "
                "Historical TWF reversal is not claimed."
            )
        else:
            outcome = REJECTED
            reason = "Tool replacement state was not confirmed."

    elif not after_conditions[fault_code]:
        outcome = VERIFIED
        reason = (
            "The target dataset-defined fault condition "
            "is no longer active."
        )

    else:
        outcome = REJECTED
        reason = (
            "The target dataset-defined fault condition "
            "remains active after intervention."
        )

    changed_variables = {}

    for field in REQUIRED_FIELDS:
        old_value = original_state[field]
        new_value = modified_state[field]

        if old_value != new_value:
            changed_variables[field] = {
                "before": old_value,
                "after": new_value,
            }

    cross_fault_effects = {
        code: {
            "before": before_conditions[code],
            "after": after_conditions[code],
            "changed": (
                before_conditions[code]
                != after_conditions[code]
            ),
        }
        for code in ("HDF", "PWF", "OSF")
        if code != fault_code
    }

    return {
        "fault_code": fault_code,
        "intervention": SUPPORTED_INTERVENTIONS[fault_code],
        "outcome": outcome,
        "reason": reason,
        "verification_scope": (
            "simulated_replacement_state"
            if fault_code == "TWF"
            else "dataset_defined_condition"
        ),
        "initial_target_condition": bool(initially_active),
        "before_conditions": before_conditions,
        "after_conditions": after_conditions,
        "intervention_details": intervention_details,
        "changed_variables": changed_variables,
        "cross_fault_effects": cross_fault_effects,
        "original_state": original_state,
        "modified_state": modified_state,
        "original_state_preserved": (
            machine_state == original_state
        ),
        "research_only": True,
    }
