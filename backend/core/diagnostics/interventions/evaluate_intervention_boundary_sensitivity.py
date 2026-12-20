
"""
SPRINT 3.4: INTERVENTION BOUNDARY SENSITIVITY EVALUATION

Research-only, one-parameter-at-a-time threshold sensitivity
experiment using the leakage-controlled RCA test cohort.

Design:
- 61 supported held-out records.
- Four supported intervention classes: HDF, PWF, OSF, TWF.
- Seven independently varied failure-rule parameters.
- Six variations per parameter: +/-1%, +/-2%, +/-5%.
- One original baseline scenario.
- 43 scenarios total.
- 2,623 total evaluations.

IMPORTANT:
- Does not modify the production intervention engine.
- Uses ground-truth labels only to assign interventions.
- Does not evaluate end-to-end diagnostic accuracy.
- TWF is represented by its wear-state proxy.
- Results are simulated dataset-rule sensitivity results,
  not evidence of real-world physical intervention efficacy.
"""

import ast
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path.cwd()

DATA_PATH = ROOT / "data" / "processed" / "ai4i_processed.csv"

MANIFEST_PATH = (
    ROOT / "reports" / "baseline" / "split_manifest_v2.json"
)

REFERENCE_RESULTS_PATH = (
    ROOT
    / "reports"
    / "sprint3"
    / "intervention_evaluation"
    / "intervention_results.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "sprint3" / "boundary_sensitivity"
)

FAULT_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")

SUPPORTED_FAULTS = ("HDF", "PWF", "OSF", "TWF")

CONDITION_NAMES = (
    "HDF",
    "PWF",
    "TWF_WEAR_THRESHOLD_REACHED",
    "OSF",
)

TARGET_CONDITION = {
    "HDF": "HDF",
    "PWF": "PWF",
    "OSF": "OSF",
    "TWF": "TWF_WEAR_THRESHOLD_REACHED",
}

PERTURBATION_PERCENTAGES = (
    -0.05,
    -0.02,
    -0.01,
    0.01,
    0.02,
    0.05,
)

EXPECTED_RCA_RECORDS = 65
EXPECTED_SUPPORTED_RECORDS = 61
EXPECTED_RNF_RECORDS = 4

VERIFIED = "VERIFIED"
REJECTED = "REJECTED"
INCONCLUSIVE = "INCONCLUSIVE"


# ============================================================
# 2. ORIGINAL DATASET THRESHOLDS
# ============================================================

ORIGINAL_THRESHOLDS = {
    "hdf_temperature_differential_k": 8.6,
    "hdf_min_rotational_speed_rpm": 1380.0,
    "pwf_min_power_w": 3500.0,
    "pwf_max_power_w": 9000.0,
    "osf_type_l_threshold": 11000.0,
    "osf_type_m_threshold": 12000.0,
    "osf_type_h_threshold": 13000.0,
}


PARAMETER_METADATA = {
    "hdf_temperature_differential_k": {
        "fault": "HDF",
        "unit": "K",
        "description": (
            "Minimum thermal differential used by the "
            "dataset-defined HDF condition."
        ),
    },
    "hdf_min_rotational_speed_rpm": {
        "fault": "HDF",
        "unit": "rpm",
        "description": (
            "Rotational-speed boundary used by the "
            "dataset-defined HDF condition."
        ),
    },
    "pwf_min_power_w": {
        "fault": "PWF",
        "unit": "W",
        "description": (
            "Lower mechanical-power boundary used by "
            "the dataset-defined PWF condition."
        ),
    },
    "pwf_max_power_w": {
        "fault": "PWF",
        "unit": "W",
        "description": (
            "Upper mechanical-power boundary used by "
            "the dataset-defined PWF condition."
        ),
    },
    "osf_type_l_threshold": {
        "fault": "OSF",
        "unit": "min_Nm",
        "description": (
            "OSF tool-wear torque threshold for product Type L."
        ),
    },
    "osf_type_m_threshold": {
        "fault": "OSF",
        "unit": "min_Nm",
        "description": (
            "OSF tool-wear torque threshold for product Type M."
        ),
    },
    "osf_type_h_threshold": {
        "fault": "OSF",
        "unit": "min_Nm",
        "description": (
            "OSF tool-wear torque threshold for product Type H."
        ),
    },
}


# ============================================================
# 3. DATASET INTEGRITY
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_experiment_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    actual_hash = sha256_file(DATA_PATH)
    expected_hash = manifest["dataset_sha256"]

    if actual_hash != expected_hash:
        raise ValueError(
            "Dataset hash does not match the Sprint 1 "
            "split manifest. Evaluation stopped."
        )

    test_udis = manifest["cohorts_udi"]["rca_test"]

    if (
        len(test_udis) != EXPECTED_RCA_RECORDS
        or len(set(test_udis)) != EXPECTED_RCA_RECORDS
    ):
        raise ValueError(
            "Expected exactly 65 unique RCA test UDIs."
        )

    df = pd.read_csv(DATA_PATH)

    if df["UDI"].duplicated().any():
        raise ValueError("Dataset contains duplicate UDIs.")

    df["UDI"] = df["UDI"].astype(int)

    test_df = df[df["UDI"].isin(test_udis)].copy()

    if len(test_df) != EXPECTED_RCA_RECORDS:
        raise ValueError(
            "Not all RCA test UDIs were found."
        )

    if set(test_df["UDI"]) != set(test_udis):
        raise ValueError(
            "RCA test cohort membership mismatch."
        )

    return manifest, test_df, actual_hash


# ============================================================
# 4. GROUND-TRUTH FAULT ASSIGNMENT
# ============================================================

def determine_ground_truth_fault(row):

    active = [
        fault
        for fault in FAULT_COLUMNS
        if int(row[fault]) == 1
    ]

    if len(active) != 1:
        raise ValueError(
            f"UDI {row['UDI']} must have exactly one "
            f"active fault label. Found: {active}"
        )

    return active[0]


def build_machine_state(row):

    state = {
        "Type": str(row["Type"]).strip().upper(),
        "Air temperature [K]": float(
            row["Air temperature [K]"]
        ),
        "Process temperature [K]": float(
            row["Process temperature [K]"]
        ),
        "Rotational speed [rpm]": float(
            row["Rotational speed [rpm]"]
        ),
        "Torque [Nm]": float(row["Torque [Nm]"]),
        "Tool wear [min]": float(row["Tool wear [min]"]),
    }

    if state["Type"] not in ("L", "M", "H"):
        raise ValueError(
            f"Invalid product type for UDI {row['UDI']}."
        )

    numeric_fields = (
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    )

    for field in numeric_fields:
        if not math.isfinite(state[field]):
            raise ValueError(
                f"Non-finite value for {field}, UDI {row['UDI']}."
            )

    if state["Rotational speed [rpm]"] <= 0:
        raise ValueError("RPM must be positive.")

    if state["Torque [Nm]"] <= 0:
        raise ValueError("Torque must be positive.")

    if state["Tool wear [min]"] < 0:
        raise ValueError("Tool wear cannot be negative.")

    return state


# ============================================================
# 5. SCENARIO GENERATION
# ============================================================

def build_scenarios():

    scenarios = [{
        "scenario_id": "BASELINE",
        "scenario_type": "BASELINE",
        "varied_parameter": "NONE",
        "adjustment_percent": 0.0,
        "original_threshold": None,
        "modified_threshold": None,
        "thresholds": deepcopy(ORIGINAL_THRESHOLDS),
    }]

    for parameter, metadata in PARAMETER_METADATA.items():

        original = float(ORIGINAL_THRESHOLDS[parameter])

        for percentage in PERTURBATION_PERCENTAGES:

            modified = original * (1.0 + percentage)

            sign = "PLUS" if percentage > 0 else "MINUS"
            percentage_label = int(abs(percentage) * 100)

            scenario_id = (
                f"{parameter.upper()}_"
                f"{sign}_{percentage_label}PCT"
            )

            thresholds = deepcopy(ORIGINAL_THRESHOLDS)
            thresholds[parameter] = modified

            scenarios.append({
                "scenario_id": scenario_id,
                "scenario_type": "OAT_VARIATION",
                "varied_parameter": parameter,
                "adjustment_percent": percentage,
                "original_threshold": original,
                "modified_threshold": modified,
                "threshold_fault": metadata["fault"],
                "threshold_unit": metadata["unit"],
                "thresholds": thresholds,
            })

    expected_scenarios = (
        1
        + len(PARAMETER_METADATA)
        * len(PERTURBATION_PERCENTAGES)
    )

    if len(scenarios) != expected_scenarios:
        raise ValueError("Unexpected scenario count.")

    scenario_ids = [
        scenario["scenario_id"]
        for scenario in scenarios
    ]

    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError("Duplicate scenario IDs generated.")

    return scenarios


# ============================================================
# 6. PARAMETERIZED FAULT-CONDITION EVALUATORS
# ============================================================

def calculate_mechanical_power_w(
    rotational_speed_rpm,
    torque_nm,
):

    return (
        float(torque_nm)
        * 2.0
        * math.pi
        * float(rotational_speed_rpm)
        / 60.0
    )


def evaluate_hdf_condition(state, thresholds):

    differential = (
        float(state["Process temperature [K]"])
        - float(state["Air temperature [K]"])
    )

    rpm = float(state["Rotational speed [rpm]"])

    return (
        differential
        < thresholds["hdf_temperature_differential_k"]
        and rpm
        < thresholds["hdf_min_rotational_speed_rpm"]
    )


def evaluate_pwf_condition(state, thresholds):

    power = calculate_mechanical_power_w(
        state["Rotational speed [rpm]"],
        state["Torque [Nm]"],
    )

    return (
        power < thresholds["pwf_min_power_w"]
        or power > thresholds["pwf_max_power_w"]
    )


def evaluate_osf_condition(state, thresholds):

    product_type = state["Type"]

    parameter_name = (
        f"osf_type_{product_type.lower()}_threshold"
    )

    threshold = thresholds[parameter_name]

    interaction = (
        float(state["Tool wear [min]"])
        * float(state["Torque [Nm]"])
    )

    return interaction > threshold


def evaluate_twf_wear_proxy(state):

    return float(state["Tool wear [min]"]) >= 200.0


def evaluate_all_conditions(state, thresholds):

    return {
        "HDF": evaluate_hdf_condition(state, thresholds),
        "PWF": evaluate_pwf_condition(state, thresholds),
        "TWF_WEAR_THRESHOLD_REACHED": (
            evaluate_twf_wear_proxy(state)
        ),
        "OSF": evaluate_osf_condition(state, thresholds),
    }


# ============================================================
# 7. PARAMETERIZED INTERVENTION TRANSFORMATIONS
# ============================================================

def apply_hdf_intervention(state, thresholds):

    original_process_temperature = float(
        state["Process temperature [K]"]
    )

    air_temperature = float(state["Air temperature [K]"])

    target_differential = thresholds[
        "hdf_temperature_differential_k"
    ]

    new_process_temperature = (
        air_temperature + target_differential
    )

    while (
        new_process_temperature - air_temperature
        < target_differential
    ):
        new_process_temperature = math.nextafter(
            new_process_temperature,
            math.inf,
        )

    state["Process temperature [K]"] = new_process_temperature

    return {
        "target_variable": "Process temperature [K]",
        "original_value": original_process_temperature,
        "new_value": new_process_temperature,
        "target_differential_k": target_differential,
        "transformation": (
            "Set process temperature to the "
            "scenario-specific HDF differential boundary."
        ),
        "feasible": True,
    }


def apply_pwf_intervention(state, thresholds):

    torque = float(state["Torque [Nm]"])
    original_rpm = float(state["Rotational speed [rpm]"])

    minimum_power = thresholds["pwf_min_power_w"]
    maximum_power = thresholds["pwf_max_power_w"]

    factor = 2.0 * math.pi * torque / 60.0

    minimum_rpm = minimum_power / factor
    maximum_rpm = maximum_power / factor

    if minimum_rpm > maximum_rpm:
        return {
            "target_variable": "Rotational speed [rpm]",
            "original_value": original_rpm,
            "new_value": original_rpm,
            "transformation": "No feasible RPM interval",
            "feasible": False,
        }

    safe_minimum = math.nextafter(minimum_rpm, math.inf)
    safe_maximum = math.nextafter(maximum_rpm, -math.inf)

    if safe_minimum > safe_maximum:
        return {
            "target_variable": "Rotational speed [rpm]",
            "original_value": original_rpm,
            "new_value": original_rpm,
            "transformation": "No representable safe RPM interval",
            "feasible": False,
        }

    new_rpm = min(
        max(original_rpm, safe_minimum),
        safe_maximum,
    )

    new_power = calculate_mechanical_power_w(
        new_rpm,
        torque,
    )

    adjustment_count = 0
    maximum_adjustments = 32

    while (
        new_power > maximum_power
        and adjustment_count < maximum_adjustments
    ):
        new_rpm = math.nextafter(new_rpm, -math.inf)

        new_power = calculate_mechanical_power_w(
            new_rpm,
            torque,
        )

        adjustment_count += 1

    while (
        new_power < minimum_power
        and adjustment_count < maximum_adjustments
    ):
        new_rpm = math.nextafter(new_rpm, math.inf)

        new_power = calculate_mechanical_power_w(
            new_rpm,
            torque,
        )

        adjustment_count += 1

    feasible = minimum_power <= new_power <= maximum_power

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
        "new_power_w": new_power,
        "minimum_power_w": minimum_power,
        "maximum_power_w": maximum_power,
        "boundary_adjustments": adjustment_count,
        "transformation": (
            "Minimum RPM adjustment into the "
            "scenario-specific mechanical power envelope."
        ),
        "feasible": feasible,
    }


def apply_osf_intervention(state, thresholds):

    product_type = state["Type"]

    parameter_name = (
        f"osf_type_{product_type.lower()}_threshold"
    )

    threshold = thresholds[parameter_name]

    wear = float(state["Tool wear [min]"])
    original_torque = float(state["Torque [Nm]"])

    if wear <= 0:
        return {
            "target_variable": "Torque [Nm]",
            "original_value": original_torque,
            "new_value": original_torque,
            "transformation": "No positive wear state available.",
            "feasible": False,
        }

    target_torque = threshold / wear
    new_torque = min(original_torque, target_torque)

    while wear * new_torque > threshold and new_torque > 0:
        new_torque = math.nextafter(new_torque, -math.inf)

    state["Torque [Nm]"] = new_torque

    return {
        "target_variable": "Torque [Nm]",
        "original_value": original_torque,
        "new_value": new_torque,
        "wear_torque_product": wear * new_torque,
        "osf_threshold": threshold,
        "transformation": (
            "Minimum torque reduction to the "
            "scenario-specific OSF boundary."
        ),
        "feasible": wear * new_torque <= threshold,
    }


def apply_twf_intervention(state):

    original_wear = float(state["Tool wear [min]"])
    state["Tool wear [min]"] = 0.0

    return {
        "target_variable": "Tool wear [min]",
        "original_value": original_wear,
        "new_value": 0.0,
        "transformation": "Simulated tool replacement.",
        "replacement_state_confirmed": (
            state["Tool wear [min]"] == 0.0
        ),
        "feasible": True,
    }


# ============================================================
# 8. PARAMETERIZED INTERVENTION ENGINE
# ============================================================

def apply_scenario_intervention(
    machine_state,
    fault_code,
    thresholds,
):

    if fault_code not in SUPPORTED_FAULTS:
        raise ValueError(f"Unsupported fault code: {fault_code}")

    original_state = deepcopy(machine_state)
    modified_state = deepcopy(machine_state)

    before_conditions = evaluate_all_conditions(
        original_state,
        thresholds,
    )

    target_name = TARGET_CONDITION[fault_code]

    target_active_before = bool(before_conditions[target_name])

    if fault_code == "HDF":
        details = apply_hdf_intervention(modified_state, thresholds)

    elif fault_code == "PWF":
        details = apply_pwf_intervention(modified_state, thresholds)

    elif fault_code == "OSF":
        details = apply_osf_intervention(modified_state, thresholds)

    else:
        details = apply_twf_intervention(modified_state)

    after_conditions = evaluate_all_conditions(
        modified_state,
        thresholds,
    )

    if not target_active_before:
        outcome = INCONCLUSIVE
        reason = (
            "Target condition was inactive before "
            "the intervention under this threshold scenario."
        )

    elif details.get("feasible") is False:
        outcome = INCONCLUSIVE
        reason = "A feasible intervention could not be established."

    elif fault_code == "TWF":

        if details["replacement_state_confirmed"]:
            outcome = VERIFIED
            reason = (
                "Simulated replacement state confirmed. "
                "Historical stochastic TWF reversal is not claimed."
            )
        else:
            outcome = REJECTED
            reason = "Simulated replacement state was not confirmed."

    elif not after_conditions[target_name]:
        outcome = VERIFIED
        reason = (
            "Target dataset-defined condition cleared "
            "under the same threshold scenario."
        )

    else:
        outcome = REJECTED
        reason = "Target dataset-defined condition remains active."

    changed_variables = {}

    for field in original_state:
        if original_state[field] != modified_state[field]:
            changed_variables[field] = {
                "before": original_state[field],
                "after": modified_state[field],
            }

    newly_activated_conditions = [
        condition
        for condition in CONDITION_NAMES
        if (
            not before_conditions[condition]
            and after_conditions[condition]
            and condition != target_name
        )
    ]

    all_rule_indicators_cleared = not any(
        after_conditions[condition]
        for condition in CONDITION_NAMES
    )

    return {
        "outcome": outcome,
        "reason": reason,
        "target_condition": target_name,
        "target_condition_active_before": target_active_before,
        "target_condition_active_after": bool(
            after_conditions[target_name]
        ),
        "before_conditions": before_conditions,
        "after_conditions": after_conditions,
        "target_verified": outcome == VERIFIED,
        "newly_activated_conditions": newly_activated_conditions,
        "cross_fault_activated": (
            len(newly_activated_conditions) > 0
        ),
        "all_rule_indicators_cleared": (
            all_rule_indicators_cleared
        ),
        "changed_variables": changed_variables,
        "intervention_details": details,
        "original_state_preserved": (
            machine_state == original_state
        ),
        "research_only": True,
    }


# ============================================================
# 9. RECORD-LEVEL EVALUATION
# ============================================================

def evaluate_record(row, scenario):

    fault = determine_ground_truth_fault(row)

    if fault == "RNF":
        return None

    machine_state = build_machine_state(row)

    result = apply_scenario_intervention(
        machine_state=machine_state,
        fault_code=fault,
        thresholds=scenario["thresholds"],
    )

    active_before = result["target_condition_active_before"]

    verified_when_active = (
        bool(result["target_verified"])
        if active_before
        else None
    )

    return {
        "UDI": int(row["UDI"]),
        "ground_truth_fault": fault,
        "product_type": machine_state["Type"],
        "scenario_id": scenario["scenario_id"],
        "scenario_type": scenario["scenario_type"],
        "varied_parameter": scenario["varied_parameter"],
        "adjustment_percent": scenario["adjustment_percent"],
        "original_threshold": scenario["original_threshold"],
        "modified_threshold": scenario["modified_threshold"],
        "threshold_fault": scenario.get("threshold_fault"),
        "threshold_unit": scenario.get("threshold_unit"),
        "threshold_configuration": json.dumps(
            scenario["thresholds"],
            sort_keys=True,
        ),
        "target_condition": result["target_condition"],
        "target_condition_active_before": active_before,
        "target_condition_active_after": (
            result["target_condition_active_after"]
        ),
        "target_verified": result["target_verified"],
        "verified_when_target_active": verified_when_active,
        "outcome": result["outcome"],
        "outcome_reason": result["reason"],
        "before_conditions": json.dumps(
            result["before_conditions"],
            sort_keys=True,
        ),
        "after_conditions": json.dumps(
            result["after_conditions"],
            sort_keys=True,
        ),
        "newly_activated_conditions": json.dumps(
            result["newly_activated_conditions"]
        ),
        "cross_fault_activated": result["cross_fault_activated"],
        "all_rule_indicators_cleared": (
            result["all_rule_indicators_cleared"]
        ),
        "changed_variables": json.dumps(
            result["changed_variables"],
            sort_keys=True,
        ),
        "intervention_details": json.dumps(
            result["intervention_details"],
            sort_keys=True,
        ),
        "original_state_preserved": (
            result["original_state_preserved"]
        ),
        "research_only": True,
    }


# ============================================================
# 10. SAFE CSV STRUCTURED-VALUE PARSING
# ============================================================

def parse_json_field(value):
    """
    Parse JSON or Python literal structures stored in CSV.

    Sprint 3.2 CSV fields may contain Python representations
    such as ['HDF'] or {'HDF': False}. These are not valid JSON.

    JSON is attempted first; ast.literal_eval is the safe
    fallback. No arbitrary code execution is performed.
    """

    if isinstance(value, (dict, list)):
        return value

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if not isinstance(value, str):
        return value

    value = value.strip()

    if not value:
        return None

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        pass

    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(
            f"Unable to parse structured CSV value: {value!r}"
        ) from exc


# ============================================================
# 11. BASELINE REPRODUCTION AUDIT
# ============================================================

def compare_baseline_with_sprint32(baseline_results):

    if not REFERENCE_RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Sprint 3.2 reference results are required "
            f"for baseline reproduction: {REFERENCE_RESULTS_PATH}"
        )

    reference = pd.read_csv(REFERENCE_RESULTS_PATH)

    required_reference_columns = {
        "UDI",
        "outcome",
        "target_verified",
        "target_condition_active_before",
        "all_rule_indicators_cleared",
        "before_conditions",
        "after_conditions",
        "newly_activated_conditions",
    }

    missing = required_reference_columns - set(reference.columns)

    if missing:
        raise ValueError(
            "Sprint 3.2 reference CSV is missing columns: "
            + ", ".join(sorted(missing))
        )

    if reference["UDI"].duplicated().any():
        raise ValueError(
            "Sprint 3.2 reference contains duplicate UDIs."
        )

    baseline = baseline_results.copy()

    if baseline["UDI"].duplicated().any():
        raise ValueError(
            "New baseline scenario contains duplicate UDIs."
        )

    reference["UDI"] = reference["UDI"].astype(int)
    baseline["UDI"] = baseline["UDI"].astype(int)

    reference = reference.set_index("UDI")
    baseline = baseline.set_index("UDI")

    if set(reference.index) != set(baseline.index):
        raise ValueError(
            "New baseline and Sprint 3.2 UDI cohorts differ."
        )

    comparisons = {
        "outcome": True,
        "target_verified": True,
        "target_condition_active_before": True,
        "all_rule_indicators_cleared": True,
        "before_conditions": True,
        "after_conditions": True,
        "newly_activated_conditions": True,
    }

    boolean_columns = (
        "target_verified",
        "target_condition_active_before",
        "all_rule_indicators_cleared",
    )

    structured_columns = (
        "before_conditions",
        "after_conditions",
        "newly_activated_conditions",
    )

    for udi in baseline.index:

        new_row = baseline.loc[udi]
        old_row = reference.loc[udi]

        if str(old_row["outcome"]) != str(new_row["outcome"]):
            comparisons["outcome"] = False

        for column in boolean_columns:

            old_value = bool(old_row[column])
            new_value = bool(new_row[column])

            if old_value != new_value:
                comparisons[column] = False

        for column in structured_columns:

            old_value = parse_json_field(old_row[column])
            new_value = parse_json_field(new_row[column])

            if old_value != new_value:
                comparisons[column] = False

    failed = [
        key
        for key, passed in comparisons.items()
        if not passed
    ]

    if failed:
        raise ValueError(
            "Baseline reproduction failed for: "
            + ", ".join(failed)
        )

    baseline_verified = int(
        baseline_results["target_verified"].sum()
    )

    baseline_clearance = int(
        baseline_results[
            "all_rule_indicators_cleared"
        ].sum()
    )

    baseline_cross = int(
        baseline_results[
            "cross_fault_activated"
        ].sum()
    )

    if baseline_verified != EXPECTED_SUPPORTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_SUPPORTED_RECORDS} verified "
            f"baseline records; found {baseline_verified}."
        )

    if baseline_clearance != 45:
        raise ValueError(
            f"Expected 45 all-rule-clear baseline records; "
            f"found {baseline_clearance}."
        )

    if baseline_cross != 1:
        raise ValueError(
            f"Expected one baseline cross-fault activation; "
            f"found {baseline_cross}."
        )

    return {
        "passed": True,
        "records_compared": len(baseline_results),
        "field_comparisons": comparisons,
        "verified": baseline_verified,
        "all_rule_indicators_cleared": baseline_clearance,
        "cross_fault_activations": baseline_cross,
    }


# ============================================================
# 12. DECISION-FLIP ANALYSIS
# ============================================================

def calculate_decision_flips(results):

    baseline = results[
        results["scenario_id"] == "BASELINE"
    ].copy()

    if len(baseline) != EXPECTED_SUPPORTED_RECORDS:
        raise ValueError("Baseline record count is incorrect.")

    baseline = baseline.set_index("UDI")

    rows = []

    for _, row in results[
        results["scenario_id"] != "BASELINE"
    ].iterrows():

        reference = baseline.loc[int(row["UDI"])]

        activation_flip = (
            bool(row["target_condition_active_before"])
            != bool(reference["target_condition_active_before"])
        )

        outcome_flip = row["outcome"] != reference["outcome"]

        verification_flip = (
            bool(row["target_verified"])
            != bool(reference["target_verified"])
        )

        cross_pattern_flip = (
            parse_json_field(row["newly_activated_conditions"])
            != parse_json_field(
                reference["newly_activated_conditions"]
            )
        )

        rows.append({
            "UDI": int(row["UDI"]),
            "ground_truth_fault": row["ground_truth_fault"],
            "product_type": row["product_type"],
            "scenario_id": row["scenario_id"],
            "varied_parameter": row["varied_parameter"],
            "adjustment_percent": row["adjustment_percent"],
            "baseline_target_active": bool(
                reference["target_condition_active_before"]
            ),
            "scenario_target_active": bool(
                row["target_condition_active_before"]
            ),
            "target_activation_flip": activation_flip,
            "baseline_outcome": reference["outcome"],
            "scenario_outcome": row["outcome"],
            "outcome_flip": outcome_flip,
            "baseline_verified": bool(reference["target_verified"]),
            "scenario_verified": bool(row["target_verified"]),
            "verification_flip": verification_flip,
            "cross_fault_pattern_flip": cross_pattern_flip,
        })

    return pd.DataFrame(rows)


# ============================================================
# 13. AGGREGATION
# ============================================================

def build_scenario_summary(results):

    rows = []

    for scenario_id, group in results.groupby(
        "scenario_id",
        sort=False,
    ):

        first = group.iloc[0]

        active_count = int(
            group["target_condition_active_before"].sum()
        )

        verified_count = int(
            group["target_verified"].sum()
        )

        active_group = group[
            group["target_condition_active_before"]
        ]

        rows.append({
            "scenario_id": scenario_id,
            "scenario_type": first["scenario_type"],
            "varied_parameter": first["varied_parameter"],
            "adjustment_percent": first["adjustment_percent"],
            "original_threshold": first["original_threshold"],
            "modified_threshold": first["modified_threshold"],
            "threshold_fault": first["threshold_fault"],
            "threshold_unit": first["threshold_unit"],
            "evaluations": int(len(group)),
            "target_active_before": active_count,
            "target_active_before_rate": float(
                group["target_condition_active_before"].mean()
            ),
            "verified": verified_count,
            "verification_rate_all": float(
                group["target_verified"].mean()
            ),
            "verification_rate_active_targets": (
                float(active_group["target_verified"].mean())
                if len(active_group)
                else np.nan
            ),
            "inconclusive": int(
                (group["outcome"] == INCONCLUSIVE).sum()
            ),
            "rejected": int(
                (group["outcome"] == REJECTED).sum()
            ),
            "cross_fault_activations": int(
                group["cross_fault_activated"].sum()
            ),
            "cross_fault_activation_rate": float(
                group["cross_fault_activated"].mean()
            ),
            "all_rule_indicators_cleared": int(
                group["all_rule_indicators_cleared"].sum()
            ),
            "all_rule_indicator_clearance_rate": float(
                group["all_rule_indicators_cleared"].mean()
            ),
        })

    return pd.DataFrame(rows)


def build_fault_summary(results):

    return (
        results.groupby(
            ["scenario_id", "ground_truth_fault"],
            sort=False,
        )
        .agg(
            evaluations=("UDI", "size"),
            target_active_before=(
                "target_condition_active_before",
                "sum",
            ),
            verified=("target_verified", "sum"),
            verification_rate=("target_verified", "mean"),
            inconclusive=(
                "outcome",
                lambda values: int(
                    (values == INCONCLUSIVE).sum()
                ),
            ),
            cross_fault_activations=(
                "cross_fault_activated",
                "sum",
            ),
            all_rule_indicators_cleared=(
                "all_rule_indicators_cleared",
                "sum",
            ),
            all_rule_indicator_clearance_rate=(
                "all_rule_indicators_cleared",
                "mean",
            ),
        )
        .reset_index()
    )


def build_product_summary(results):

    return (
        results.groupby(
            ["scenario_id", "product_type"],
            sort=False,
        )
        .agg(
            evaluations=("UDI", "size"),
            target_active_before=(
                "target_condition_active_before",
                "sum",
            ),
            verified=("target_verified", "sum"),
            verification_rate=("target_verified", "mean"),
            cross_fault_activations=(
                "cross_fault_activated",
                "sum",
            ),
            all_rule_indicators_cleared=(
                "all_rule_indicators_cleared",
                "sum",
            ),
            all_rule_indicator_clearance_rate=(
                "all_rule_indicators_cleared",
                "mean",
            ),
        )
        .reset_index()
    )


def build_parameter_summary(
    scenario_summary,
    decision_flips,
):

    variations = scenario_summary[
        scenario_summary["scenario_type"] == "OAT_VARIATION"
    ].copy()

    flip_summary = (
        decision_flips.groupby(
            [
                "scenario_id",
                "varied_parameter",
                "adjustment_percent",
            ],
            sort=False,
        )
        .agg(
            target_activation_flips=(
                "target_activation_flip",
                "sum",
            ),
            outcome_flips=("outcome_flip", "sum"),
            verification_flips=("verification_flip", "sum"),
            cross_fault_pattern_flips=(
                "cross_fault_pattern_flip",
                "sum",
            ),
        )
        .reset_index()
    )

    return variations.merge(
        flip_summary,
        on=[
            "scenario_id",
            "varied_parameter",
            "adjustment_percent",
        ],
        how="left",
        validate="one_to_one",
    )


# ============================================================
# 14. JSON SUMMARY
# ============================================================

def build_json_summary(
    dataset_hash,
    scenarios,
    results,
    scenario_summary,
    baseline_audit,
):

    baseline = scenario_summary[
        scenario_summary["scenario_id"] == "BASELINE"
    ].iloc[0]

    return {
        "experiment": (
            "Sprint 3.4 intervention boundary sensitivity analysis"
        ),
        "method": (
            "One-parameter-at-a-time threshold sensitivity analysis"
        ),
        "dataset": "AI4I processed dataset",
        "dataset_sha256": dataset_hash,
        "cohort": "rca_test",
        "total_rca_test_records": EXPECTED_RCA_RECORDS,
        "supported_intervention_records": EXPECTED_SUPPORTED_RECORDS,
        "excluded_rnf_records": EXPECTED_RNF_RECORDS,
        "scenario_count": len(scenarios),
        "evaluations_per_scenario": EXPECTED_SUPPORTED_RECORDS,
        "total_evaluations": len(results),
        "threshold_adjustments_percent": [-5, -2, -1, 1, 2, 5],
        "one_parameter_at_a_time": True,
        "combined_threshold_variations_included": False,
        "ground_truth_used_for_intervention_assignment": True,
        "end_to_end_diagnostic_accuracy_evaluated": False,
        "research_only": True,
        "baseline_reproduction_audit": baseline_audit,
        "original_thresholds": ORIGINAL_THRESHOLDS,
        "parameter_metadata": PARAMETER_METADATA,
        "baseline_results": {
            "evaluations": int(baseline["evaluations"]),
            "verified": int(baseline["verified"]),
            "verification_rate_all": float(
                baseline["verification_rate_all"]
            ),
            "all_rule_indicators_cleared": int(
                baseline["all_rule_indicators_cleared"]
            ),
            "cross_fault_activations": int(
                baseline["cross_fault_activations"]
            ),
        },
        "limitations": [
            (
                "Ground-truth fault labels assign interventions; "
                "this is not an end-to-end diagnosis evaluation."
            ),
            (
                "Thresholds reproduce AI4I synthetic dataset rules "
                "and are not certified industrial safety limits."
            ),
            (
                "Threshold sensitivity does not establish "
                "real-world physical validity."
            ),
            (
                "TWF uses the wear >= 200 minute proxy and does not "
                "reconstruct the original stochastic failure event."
            ),
            (
                "Only three Type H records are present in the "
                "supported held-out cohort."
            ),
            (
                "No Type H OSF records are present in the held-out "
                "cohort; Type H OSF performance cannot be inferred."
            ),
            (
                "The held-out cohort contains only 61 supported "
                "records, limiting generalization."
            ),
            (
                "One-parameter-at-a-time analysis does not measure "
                "interactions among simultaneous threshold changes."
            ),
            (
                "Rule-indicator clearance is not physical "
                "machine recovery."
            ),
        ],
    }


# ============================================================
# 15. MAIN EXPERIMENT
# ============================================================

def main():

    print("\nSPRINT 3.4: INTERVENTION BOUNDARY SENSITIVITY")
    print("=" * 70)

    manifest, test_df, dataset_hash = load_experiment_data()

    print("Dataset hash: VERIFIED")
    print(f"RCA test records: {len(test_df)}")

    scenarios = build_scenarios()

    print(f"Scenarios generated: {len(scenarios)}")

    supported_rows = []
    excluded_rnf = 0

    for _, row in test_df.iterrows():

        fault = determine_ground_truth_fault(row)

        if fault == "RNF":
            excluded_rnf += 1
        else:
            supported_rows.append(row)

    if (
        len(supported_rows) != EXPECTED_SUPPORTED_RECORDS
        or excluded_rnf != EXPECTED_RNF_RECORDS
    ):
        raise ValueError(
            "Unexpected held-out cohort composition: "
            f"supported={len(supported_rows)}, "
            f"RNF={excluded_rnf}"
        )

    print(f"Supported records: {len(supported_rows)}")
    print(f"Excluded RNF records: {excluded_rnf}")

    all_results = []

    for scenario_index, scenario in enumerate(
        scenarios,
        start=1,
    ):

        scenario_results = []

        for row in supported_rows:

            result = evaluate_record(row, scenario)

            if result is not None:
                scenario_results.append(result)

        if len(scenario_results) != EXPECTED_SUPPORTED_RECORDS:
            raise ValueError(
                f"Scenario {scenario['scenario_id']} "
                "has an unexpected record count."
            )

        all_results.extend(scenario_results)

        print(
            f"[{scenario_index:02d}/{len(scenarios)}] "
            f"{scenario['scenario_id']}: "
            f"{len(scenario_results)} evaluations"
        )

    results_df = pd.DataFrame(all_results)

    expected_total = len(scenarios) * EXPECTED_SUPPORTED_RECORDS

    if len(results_df) != expected_total:
        raise ValueError(
            f"Expected {expected_total} evaluations; "
            f"found {len(results_df)}."
        )

    if results_df.duplicated(
        subset=["UDI", "scenario_id"]
    ).any():
        raise ValueError(
            "Duplicate UDI/scenario evaluations detected."
        )

    # --------------------------------------------------------
    # Baseline reproduction
    # --------------------------------------------------------

    baseline_results = results_df[
        results_df["scenario_id"] == "BASELINE"
    ].copy()

    baseline_audit = compare_baseline_with_sprint32(
        baseline_results
    )

    print("\nBASELINE REPRODUCTION AUDIT")
    print("-" * 55)
    print(
        "Reference records compared:",
        baseline_audit["records_compared"],
    )
    print(
        "Baseline verified:",
        baseline_audit["verified"],
    )
    print(
        "Baseline all-rule-clear:",
        baseline_audit["all_rule_indicators_cleared"],
    )
    print(
        "Baseline cross-fault activations:",
        baseline_audit["cross_fault_activations"],
    )
    print("Sprint 3.2 baseline reproduced: PASS")

    # --------------------------------------------------------
    # Decision-flip analysis
    # --------------------------------------------------------

    decision_flips = calculate_decision_flips(results_df)

    # --------------------------------------------------------
    # Aggregate reports
    # --------------------------------------------------------

    scenario_summary = build_scenario_summary(results_df)
    fault_summary = build_fault_summary(results_df)
    product_summary = build_product_summary(results_df)

    parameter_summary = build_parameter_summary(
        scenario_summary,
        decision_flips,
    )

    json_summary = build_json_summary(
        dataset_hash,
        scenarios,
        results_df,
        scenario_summary,
        baseline_audit,
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_files = {
        "boundary_sensitivity_record_results.csv": results_df,
        "boundary_sensitivity_scenario_summary.csv": scenario_summary,
        "boundary_sensitivity_by_fault.csv": fault_summary,
        "boundary_sensitivity_by_product_type.csv": product_summary,
        "boundary_sensitivity_decision_flips.csv": decision_flips,
        "boundary_sensitivity_parameter_summary.csv": parameter_summary,
    }

    for filename, dataframe in output_files.items():

        path = OUTPUT_DIR / filename

        dataframe.to_csv(path, index=False)

    json_path = (
        OUTPUT_DIR / "boundary_sensitivity_summary.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_summary,
            file,
            indent=4,
            allow_nan=False,
        )

    # --------------------------------------------------------
    # Display summary
    # --------------------------------------------------------

    print("\nEXPERIMENT SUMMARY")
    print("=" * 70)

    print(f"Scenarios: {len(scenarios)}")
    print(f"Records per scenario: {EXPECTED_SUPPORTED_RECORDS}")
    print(f"Total evaluations: {len(results_df)}")

    print("\nBASELINE RESULTS")
    print("-" * 55)

    print(
        scenario_summary[
            scenario_summary["scenario_id"] == "BASELINE"
        ][
            [
                "evaluations",
                "target_active_before",
                "verified",
                "verification_rate_all",
                "cross_fault_activations",
                "all_rule_indicators_cleared",
            ]
        ].to_string(index=False)
    )

    print("\nMOST SENSITIVE SCENARIOS")
    print("-" * 55)

    print(
        parameter_summary[
            [
                "varied_parameter",
                "adjustment_percent",
                "target_activation_flips",
                "outcome_flips",
                "verification_flips",
            ]
        ]
        .sort_values(
            [
                "verification_flips",
                "target_activation_flips",
            ],
            ascending=False,
        )
        .head(10)
        .to_string(index=False)
    )

    print("\nOUTPUT DIRECTORY")
    print("-" * 55)
    print(OUTPUT_DIR)

    for filename in output_files:
        print(filename)

    print(json_path.name)

    print(
        "\nSPRINT 3.4 BOUNDARY SENSITIVITY "
        "EVALUATION COMPLETED"
    )


if __name__ == "__main__":
    main()
