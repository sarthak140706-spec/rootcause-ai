
"""
Sprint 3.4: Independent Boundary Sensitivity Validation.

Audits the generated Sprint 3.4 outputs without modifying them.

Checks:
1. Dataset/cohort metadata and experiment dimensions.
2. Record-level integrity and outcome consistency.
3. Independent Sprint 3.2 baseline reproduction.
4. Scenario, fault, product-type and parameter aggregates.
5. Decision-flip consistency.
6. JSON metadata and CSV/JSON agreement.

Run:
python -m backend.core.diagnostics.interventions.validate_intervention_boundary_sensitivity
"""

import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "sprint3"
    / "boundary_sensitivity"
)

REFERENCE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "sprint3"
    / "intervention_evaluation"
    / "intervention_results.csv"
)

SUMMARY_JSON = OUTPUT_DIR / "boundary_sensitivity_summary.json"

FILES = {
    "records": OUTPUT_DIR / "boundary_sensitivity_record_results.csv",
    "scenarios": OUTPUT_DIR / "boundary_sensitivity_scenario_summary.csv",
    "faults": OUTPUT_DIR / "boundary_sensitivity_by_fault.csv",
    "products": OUTPUT_DIR / "boundary_sensitivity_by_product_type.csv",
    "flips": OUTPUT_DIR / "boundary_sensitivity_decision_flips.csv",
    "parameters": OUTPUT_DIR / "boundary_sensitivity_parameter_summary.csv",
}

EXPECTED_SCENARIOS = 43
EXPECTED_VARIATIONS = 42
EXPECTED_RECORDS_PER_SCENARIO = 61
EXPECTED_TOTAL_RECORDS = 2623
EXPECTED_DECISION_FLIPS = 2562

EXPECTED_FAULTS = {"HDF", "PWF", "OSF", "TWF"}
EXPECTED_PRODUCT_TYPES = {"L", "M", "H"}

TWF_CONDITION_KEY = "TWF_WEAR_THRESHOLD_REACHED"

NUMERIC_TOLERANCE = 1e-9


class BoundarySensitivityValidator:

    def __init__(self):
        self.checks_passed = 0
        self.checks_failed = 0
        self.errors = []

        self.records = None
        self.scenarios = None
        self.faults = None
        self.products = None
        self.flips = None
        self.parameters = None
        self.reference = None
        self.metadata = None

    def check(self, description, condition):
        if condition:
            self.checks_passed += 1
            print(f"PASS: {description}")
        else:
            self.checks_failed += 1
            self.errors.append(description)
            print(f"FAIL: {description}")

    @staticmethod
    def parse_structured(value):
        if isinstance(value, (dict, list, tuple)):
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
                f"Cannot parse structured value: {value[:150]}"
            ) from exc

    @staticmethod
    def parse_bool(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)

        if value is None:
            raise ValueError("Boolean value is missing.")

        if isinstance(value, (int, np.integer)):
            if value in (0, 1):
                return bool(value)

        if isinstance(value, str):
            normalized = value.strip().lower()

            if normalized in {"true", "1"}:
                return True

            if normalized in {"false", "0"}:
                return False

        raise ValueError(f"Invalid boolean value: {value!r}")

    @staticmethod
    def close(actual, expected):
        try:
            return math.isclose(
                float(actual),
                float(expected),
                rel_tol=NUMERIC_TOLERANCE,
                abs_tol=NUMERIC_TOLERANCE,
            )
        except (TypeError, ValueError):
            return False

    @staticmethod
    def target_condition_key(fault):
        if fault == "TWF":
            return TWF_CONDITION_KEY

        return fault

    def require_columns(self, dataframe, required, description):
        missing = set(required) - set(dataframe.columns)

        self.check(
            f"{description}: required columns present",
            not missing,
        )

        if missing:
            print(f"  Missing columns: {sorted(missing)}")

        return not missing

    def load_files(self):
        print("\n" + "=" * 72)
        print("SPRINT 3.4: INDEPENDENT BOUNDARY SENSITIVITY VALIDATION")
        print("=" * 72)

        missing_files = []

        for name, path in FILES.items():
            if not path.exists():
                missing_files.append(str(path))

        for path in (REFERENCE_PATH, SUMMARY_JSON):
            if not path.exists():
                missing_files.append(str(path))

        self.check(
            "All required experiment and reference files exist",
            not missing_files,
        )

        if missing_files:
            for path in missing_files:
                print(f"  Missing: {path}")

            return False

        try:
            self.records = pd.read_csv(FILES["records"])
            self.scenarios = pd.read_csv(FILES["scenarios"])
            self.faults = pd.read_csv(FILES["faults"])
            self.products = pd.read_csv(FILES["products"])
            self.flips = pd.read_csv(FILES["flips"])
            self.parameters = pd.read_csv(FILES["parameters"])
            self.reference = pd.read_csv(REFERENCE_PATH)

            with open(SUMMARY_JSON, "r", encoding="utf-8") as file:
                self.metadata = json.load(file)

        except Exception as exc:
            self.check(
                f"All experiment outputs can be loaded: {exc}",
                False,
            )
            return False

        self.check(
            "All CSV and JSON files loaded successfully",
            True,
        )

        return True

    def validate_metadata(self):
        print("\n[1] EXPERIMENT METADATA")

        metadata = self.metadata

        checks = [
            (
                "Correct experiment identifier",
                metadata.get("experiment")
                == "Sprint 3.4 intervention boundary sensitivity analysis",
            ),
            (
                "One-parameter-at-a-time design declared",
                metadata.get("one_parameter_at_a_time") is True,
            ),
            (
                "Combined threshold variations excluded",
                metadata.get("combined_threshold_variations_included")
                is False,
            ),
            (
                "Ground-truth intervention assignment disclosed",
                metadata.get("ground_truth_used_for_intervention_assignment")
                is True,
            ),
            (
                "End-to-end diagnostic accuracy not claimed",
                metadata.get("end_to_end_diagnostic_accuracy_evaluated")
                is False,
            ),
            (
                "Experiment marked research-only",
                metadata.get("research_only") is True,
            ),
            (
                "Correct cohort",
                metadata.get("cohort") == "rca_test",
            ),
            (
                "Expected original cohort size",
                metadata.get("total_rca_test_records") == 65,
            ),
            (
                "Expected supported records",
                metadata.get("supported_intervention_records") == 61,
            ),
            (
                "Expected RNF exclusions",
                metadata.get("excluded_rnf_records") == 4,
            ),
            (
                "Expected scenario count",
                metadata.get("scenario_count") == EXPECTED_SCENARIOS,
            ),
            (
                "Expected evaluations per scenario",
                metadata.get("evaluations_per_scenario")
                == EXPECTED_RECORDS_PER_SCENARIO,
            ),
            (
                "Expected total evaluation count",
                metadata.get("total_evaluations") == EXPECTED_TOTAL_RECORDS,
            ),
            (
                "Expected threshold adjustments",
                metadata.get("threshold_adjustments_percent")
                == [-5, -2, -1, 1, 2, 5],
            ),
            (
                "All required research limitations documented",
                len(metadata.get("limitations", [])) >= 8,
            ),
        ]

        for description, condition in checks:
            self.check(description, condition)

        baseline_audit = metadata.get(
            "baseline_reproduction_audit", {}
        )

        self.check(
            "Metadata records successful baseline reproduction",
            baseline_audit.get("passed") is True,
        )

        self.check(
            "Metadata baseline comparison includes 61 records",
            baseline_audit.get("records_compared") == 61,
        )

        expected_hash = metadata.get("dataset_sha256")

        self.check(
            "Dataset SHA256 metadata is present",
            isinstance(expected_hash, str)
            and len(expected_hash) == 64,
        )

    def validate_structure(self):
        print("\n[2] OUTPUT STRUCTURE")

        self.check(
            "Record CSV contains 2,623 evaluations",
            len(self.records) == EXPECTED_TOTAL_RECORDS,
        )

        self.check(
            "Scenario summary contains 43 scenarios",
            len(self.scenarios) == EXPECTED_SCENARIOS,
        )

        self.check(
            "Parameter summary contains 42 variations",
            len(self.parameters) == EXPECTED_VARIATIONS,
        )

        self.check(
            "Decision-flip CSV contains 2,562 comparisons",
            len(self.flips) == EXPECTED_DECISION_FLIPS,
        )

        self.check(
            "Fault summary contains 172 groups",
            len(self.faults) == EXPECTED_SCENARIOS * 4,
        )

        self.check(
            "Product summary contains 129 groups",
            len(self.products) == EXPECTED_SCENARIOS * 3,
        )

        record_columns = [
            "UDI", "ground_truth_fault", "product_type",
            "scenario_id", "scenario_type", "target_condition",
            "target_condition_active_before",
            "target_condition_active_after", "target_verified",
            "outcome", "before_conditions", "after_conditions",
            "newly_activated_conditions", "cross_fault_activated",
            "all_rule_indicators_cleared",
            "original_state_preserved", "research_only",
        ]

        scenario_columns = [
            "scenario_id", "evaluations", "target_active_before",
            "verified", "verification_rate_all", "inconclusive",
            "rejected", "cross_fault_activations",
            "all_rule_indicators_cleared",
        ]

        fault_columns = [
            "scenario_id", "ground_truth_fault", "evaluations",
            "target_active_before", "verified",
            "verification_rate", "cross_fault_activations",
        ]

        product_columns = [
            "scenario_id", "product_type", "evaluations",
            "target_active_before", "verified",
            "verification_rate", "cross_fault_activations",
        ]

        flip_columns = [
            "UDI", "scenario_id", "baseline_target_active",
            "scenario_target_active", "target_activation_flip",
            "baseline_outcome", "scenario_outcome", "outcome_flip",
            "baseline_verified", "scenario_verified",
            "verification_flip", "cross_fault_pattern_flip",
        ]

        parameter_columns = [
            "scenario_id", "varied_parameter",
            "adjustment_percent", "original_threshold",
            "modified_threshold", "evaluations",
            "target_active_before", "verified",
            "verification_rate_all",
            "verification_rate_active_targets",
            "inconclusive", "rejected",
            "cross_fault_activations",
            "all_rule_indicators_cleared",
            "target_activation_flips", "outcome_flips",
            "verification_flips", "cross_fault_pattern_flips",
        ]

        self.require_columns(
            self.records, record_columns, "Record results"
        )

        self.require_columns(
            self.scenarios, scenario_columns, "Scenario summary"
        )

        self.require_columns(
            self.faults, fault_columns, "Fault summary"
        )

        self.require_columns(
            self.products, product_columns, "Product summary"
        )

        self.require_columns(
            self.flips, flip_columns, "Decision flips"
        )

        self.require_columns(
            self.parameters, parameter_columns, "Parameter summary"
        )

    def prepare_record_data(self):
        boolean_columns = [
            "target_condition_active_before",
            "target_condition_active_after",
            "target_verified",
            "cross_fault_activated",
            "all_rule_indicators_cleared",
            "original_state_preserved",
            "research_only",
        ]

        for column in boolean_columns:
            self.records[column] = self.records[column].map(
                self.parse_bool
            )

        structured_columns = [
            "before_conditions",
            "after_conditions",
            "newly_activated_conditions",
        ]

        for column in structured_columns:
            self.records[column] = self.records[column].map(
                self.parse_structured
            )

        self.flips = self.flips.copy()

        flip_boolean_columns = [
            "baseline_target_active",
            "scenario_target_active",
            "target_activation_flip",
            "baseline_verified",
            "scenario_verified",
            "verification_flip",
            "outcome_flip",
            "cross_fault_pattern_flip",
        ]

        for column in flip_boolean_columns:
            self.flips[column] = self.flips[column].map(
                self.parse_bool
            )

        # Normalize identifiers before any record/flip lookup.
        self.records["UDI"] = self.records["UDI"].astype(str)
        self.flips["UDI"] = self.flips["UDI"].astype(str)

        self.reference["UDI"] = self.reference["UDI"].astype(str)

    def validate_cohort(self):
        print("\n[3] COHORT AND RECORD INTEGRITY")

        records = self.records

        self.check(
            "All scenario IDs are present",
            records["scenario_id"].notna().all(),
        )

        self.check(
            "All UDIs are present",
            records["UDI"].notna().all(),
        )

        self.check(
            "Each scenario contains 61 records",
            bool(
                (records.groupby("scenario_id").size() == 61).all()
            ),
        )

        self.check(
            "No duplicate UDI within a scenario",
            not records.duplicated(
                subset=["scenario_id", "UDI"]
            ).any(),
        )

        self.check(
            "Exactly 43 distinct scenario IDs",
            records["scenario_id"].nunique() == 43,
        )

        self.check(
            "Exactly 61 distinct held-out UDIs",
            records["UDI"].nunique() == 61,
        )

        baseline_ids = set(
            records.loc[
                records["scenario_id"] == "BASELINE", "UDI"
            ]
        )

        all_scenario_ids_match = True

        for scenario_id, group in records.groupby("scenario_id"):
            current_ids = set(group["UDI"])

            if current_ids != baseline_ids:
                all_scenario_ids_match = False
                break

        self.check(
            "Every scenario uses the same 61 held-out UDIs",
            all_scenario_ids_match,
        )

        self.check(
            "Only supported fault classes are evaluated",
            set(records["ground_truth_fault"].unique())
            == EXPECTED_FAULTS,
        )

        self.check(
            "Only expected product types are present",
            set(records["product_type"].unique())
            == EXPECTED_PRODUCT_TYPES,
        )

        self.check(
            "No RNF intervention records are included",
            "RNF" not in set(records["ground_truth_fault"]),
        )

        expected_fault_counts = {
            "HDF": 21,
            "OSF": 16,
            "PWF": 16,
            "TWF": 8,
        }

        actual_fault_counts = (
            records.loc[
                records["scenario_id"] == "BASELINE"
            ]["ground_truth_fault"]
            .value_counts()
            .to_dict()
        )

        self.check(
            "Baseline fault distribution matches held-out cohort",
            actual_fault_counts == expected_fault_counts,
        )

        self.check(
            "Every intervention is marked research-only",
            records["research_only"].all(),
        )

        self.check(
            "Original machine states are preserved",
            records["original_state_preserved"].all(),
        )

    def validate_record_logic(self):
        print("\n[4] RECORD-LEVEL LOGIC")

        records = self.records

        outcome_logic_valid = True
        target_logic_valid = True
        cross_logic_valid = True
        clearance_logic_valid = True
        condition_logic_valid = True

        for row in records.itertuples(index=False):
            before = row.before_conditions
            after = row.after_conditions
            newly_activated = row.newly_activated_conditions

            if not isinstance(before, dict) or not isinstance(after, dict):
                condition_logic_valid = False
                continue

            fault = row.ground_truth_fault
            target_key = self.target_condition_key(fault)

            if target_key not in before or target_key not in after:
                target_logic_valid = False
                continue

            active_before = bool(before[target_key])
            active_after = bool(after[target_key])

            expected_outcome = (
                "INCONCLUSIVE"
                if not active_before
                else "REJECTED"
                if active_after
                else "VERIFIED"
            )

            if row.outcome != expected_outcome:
                outcome_logic_valid = False

            if row.target_condition_active_before != active_before:
                target_logic_valid = False

            if row.target_condition_active_after != active_after:
                target_logic_valid = False

            if row.target_verified != (row.outcome == "VERIFIED"):
                target_logic_valid = False

            if row.target_verified != (not active_after and active_before):
                target_logic_valid = False

            expected_new = sorted(
                key
                for key, value in after.items()
                if bool(value)
                and not bool(before.get(key, False))
                and key != target_key
            )

            if not isinstance(newly_activated, (list, tuple)):
                cross_logic_valid = False
                continue

            actual_new = sorted(newly_activated)

            if actual_new != expected_new:
                cross_logic_valid = False

            if row.cross_fault_activated != bool(expected_new):
                cross_logic_valid = False

            expected_clear = not any(
                bool(value) for value in after.values()
            )

            if row.all_rule_indicators_cleared != expected_clear:
                clearance_logic_valid = False

        self.check(
            "Outcome agrees with target condition before and after intervention",
            outcome_logic_valid,
        )

        self.check(
            "Target activation and verification flags are consistent",
            target_logic_valid,
        )

        self.check(
            "New cross-fault activations are independently consistent",
            cross_logic_valid,
        )

        self.check(
            "All-rule-indicator clearance matches after-conditions",
            clearance_logic_valid,
        )

        self.check(
            "Before/after condition structures are valid",
            condition_logic_valid,
        )

        valid_outcomes = {
            "VERIFIED", "REJECTED", "INCONCLUSIVE"
        }

        self.check(
            "Only valid intervention outcomes are present",
            set(records["outcome"].unique()).issubset(valid_outcomes),
        )

        self.check(
            "No rejected outcomes in this experiment",
            int((records["outcome"] == "REJECTED").sum()) == 0,
        )

        expected_target_conditions = {
            "HDF": "HDF",
            "PWF": "PWF",
            "OSF": "OSF",
            "TWF": TWF_CONDITION_KEY,
        }

        expected_targets = records["ground_truth_fault"].map(
            expected_target_conditions
        )

        self.check(
            "Every record's target condition matches its fault class",
            (
                records["target_condition"] == expected_targets
            ).all(),
        )

    def validate_baseline(self):
        print("\n[5] INDEPENDENT SPRINT 3.2 BASELINE REPRODUCTION")

        baseline = self.records[
            self.records["scenario_id"] == "BASELINE"
        ].copy()

        reference = self.reference.copy()

        self.check(
            "Sprint 3.2 reference contains 61 records",
            len(reference) == 61,
        )

        self.check(
            "Sprint 3.2 reference has unique UDIs",
            not reference["UDI"].duplicated().any(),
        )

        baseline = baseline.set_index("UDI").sort_index()
        reference = reference.set_index("UDI").sort_index()

        self.check(
            "Baseline and Sprint 3.2 UDI sets match",
            set(baseline.index) == set(reference.index),
        )

        if set(baseline.index) != set(reference.index):
            return

        comparisons = {
            "ground_truth_fault": "ground_truth_fault",
            "outcome": "outcome",
            "target_verified": "target_verified",
            "target_condition_active_before":
                "target_condition_active_before",
            "all_rule_indicators_cleared":
                "all_rule_indicators_cleared",
            "newly_activated_conditions":
                "newly_activated_conditions",
            "before_conditions": "before_conditions",
            "after_conditions": "after_conditions",
        }

        comparison_results = {}

        for current_column, reference_column in comparisons.items():
            matched = True

            for udi in baseline.index:
                current_value = baseline.loc[udi, current_column]
                reference_value = reference.loc[udi, reference_column]

                if current_column in {
                    "newly_activated_conditions",
                    "before_conditions",
                    "after_conditions",
                }:
                    current_value = self.parse_structured(current_value)
                    reference_value = self.parse_structured(reference_value)

                    if isinstance(current_value, dict):
                        current_value = {
                            key: bool(value)
                            for key, value in current_value.items()
                        }

                    if isinstance(reference_value, dict):
                        reference_value = {
                            key: bool(value)
                            for key, value in reference_value.items()
                        }

                    if isinstance(current_value, (list, tuple)):
                        current_value = sorted(current_value)

                    if isinstance(reference_value, (list, tuple)):
                        reference_value = sorted(reference_value)

                elif current_column in {
                    "target_verified",
                    "target_condition_active_before",
                    "all_rule_indicators_cleared",
                }:
                    current_value = self.parse_bool(current_value)
                    reference_value = self.parse_bool(reference_value)

                if current_value != reference_value:
                    matched = False
                    break

            comparison_results[current_column] = matched

            self.check(
                f"Baseline matches Sprint 3.2 field: {current_column}",
                matched,
            )

        self.check(
            "All independent baseline field comparisons pass",
            all(comparison_results.values()),
        )

        baseline_verified = int(
            baseline["target_verified"].sum()
        )

        baseline_clear = int(
            baseline["all_rule_indicators_cleared"].sum()
        )

        baseline_cross = int(
            self.records.loc[
                self.records["scenario_id"] == "BASELINE",
                "cross_fault_activated",
            ].sum()
        )

        self.check(
            "Baseline verified count equals 61",
            baseline_verified == 61,
        )

        self.check(
            "Baseline all-rule clearance count equals 45",
            baseline_clear == 45,
        )

        self.check(
            "Baseline cross-fault activation count equals 1",
            baseline_cross == 1,
        )

        json_baseline = self.metadata.get(
            "baseline_reproduction_audit", {}
        )

        self.check(
            "Independent baseline result agrees with JSON audit",
            json_baseline.get("passed") is True
            and json_baseline.get("verified") == baseline_verified
            and json_baseline.get("all_rule_indicators_cleared")
            == baseline_clear
            and json_baseline.get("cross_fault_activations")
            == baseline_cross,
        )

    def calculate_aggregate(self, group):
        active = int(
            group["target_condition_active_before"].sum()
        )

        verified = int(group["target_verified"].sum())

        inconclusive = int(
            (group["outcome"] == "INCONCLUSIVE").sum()
        )

        rejected = int(
            (group["outcome"] == "REJECTED").sum()
        )

        cross = int(group["cross_fault_activated"].sum())

        cleared = int(
            group["all_rule_indicators_cleared"].sum()
        )

        evaluations = len(group)

        return {
            "evaluations": evaluations,
            "target_active_before": active,
            "target_active_before_rate": active / evaluations,
            "verified": verified,
            "verification_rate": verified / evaluations,
            "verification_rate_active_targets": (
                verified / active if active else 0.0
            ),
            "inconclusive": inconclusive,
            "rejected": rejected,
            "cross_fault_activations": cross,
            "cross_fault_activation_rate": cross / evaluations,
            "all_rule_indicators_cleared": cleared,
            "all_rule_indicator_clearance_rate": (
                cleared / evaluations
            ),
        }

    def validate_aggregate_table(
        self,
        summary,
        group_columns,
        description,
        column_mapping,
    ):
        valid = True

        expected_groups = self.records.groupby(
            group_columns,
            dropna=False,
        )

        actual_lookup = {}

        for _, row in summary.iterrows():
            key = tuple(row[column] for column in group_columns)

            if len(key) == 1:
                key = key[0]

            if key in actual_lookup:
                valid = False

            actual_lookup[key] = row

        if len(actual_lookup) != len(expected_groups):
            valid = False

        for key, group in expected_groups:
            # Pandas returns a tuple for a single-column groupby.
            if len(group_columns) == 1 and isinstance(key, tuple):
                lookup_key = key[0]
            else:
                lookup_key = key

            if lookup_key not in actual_lookup:
                valid = False
                continue

            summary_row = actual_lookup[lookup_key]
            expected = self.calculate_aggregate(group)

            for aggregate_name, summary_column in column_mapping.items():
                if summary_column not in summary.columns:
                    valid = False
                    continue

                actual_value = summary_row[summary_column]
                expected_value = expected[aggregate_name]

                if aggregate_name in {
                    "evaluations",
                    "target_active_before",
                    "verified",
                    "inconclusive",
                    "rejected",
                    "cross_fault_activations",
                    "all_rule_indicators_cleared",
                }:
                    if int(actual_value) != int(expected_value):
                        valid = False
                else:
                    if not self.close(actual_value, expected_value):
                        valid = False

        self.check(
            f"{description} independently reconciles with record results",
            valid,
        )

    def validate_aggregates(self):
        print("\n[6] INDEPENDENT AGGREGATE VALIDATION")

        scenario_mapping = {
            "evaluations": "evaluations",
            "target_active_before": "target_active_before",
            "target_active_before_rate": "target_active_before_rate",
            "verified": "verified",
            "verification_rate": "verification_rate_all",
            "verification_rate_active_targets":
                "verification_rate_active_targets",
            "inconclusive": "inconclusive",
            "rejected": "rejected",
            "cross_fault_activations": "cross_fault_activations",
            "cross_fault_activation_rate":
                "cross_fault_activation_rate",
            "all_rule_indicators_cleared":
                "all_rule_indicators_cleared",
            "all_rule_indicator_clearance_rate":
                "all_rule_indicator_clearance_rate",
        }

        fault_mapping = {
            "evaluations": "evaluations",
            "target_active_before": "target_active_before",
            "verified": "verified",
            "verification_rate": "verification_rate",
            "cross_fault_activations": "cross_fault_activations",
            "all_rule_indicators_cleared":
                "all_rule_indicators_cleared",
            "all_rule_indicator_clearance_rate":
                "all_rule_indicator_clearance_rate",
        }

        product_mapping = fault_mapping.copy()

        self.validate_aggregate_table(
            self.scenarios,
            ["scenario_id"],
            "Scenario summaries",
            scenario_mapping,
        )

        self.validate_aggregate_table(
            self.faults,
            ["scenario_id", "ground_truth_fault"],
            "Fault-level summaries",
            fault_mapping,
        )

        self.validate_aggregate_table(
            self.products,
            ["scenario_id", "product_type"],
            "Product-type summaries",
            product_mapping,
        )

        self.check(
            "Scenario summary includes exactly one baseline",
            int(
                (self.scenarios["scenario_id"] == "BASELINE").sum()
            ) == 1,
        )

        self.check(
            "Parameter summary excludes baseline",
            "BASELINE" not in set(self.parameters["scenario_id"]),
        )

        self.check(
            "All 42 variation scenarios appear in parameter summary",
            set(self.parameters["scenario_id"])
            == set(self.scenarios["scenario_id"]) - {"BASELINE"},
        )

    def validate_decision_flips(self):
        print("\n[7] DECISION-FLIP VALIDATION")

        # Both records and flips have already been normalized to strings.
        baseline = self.records[
            self.records["scenario_id"] == "BASELINE"
        ].copy()

        baseline_lookup = baseline.set_index("UDI")

        scenario_lookup = self.records.set_index(
            ["scenario_id", "UDI"]
        )

        flips_valid = True

        for row in self.flips.itertuples(index=False):
            udi = str(row.UDI)
            scenario_id = row.scenario_id

            if udi not in baseline_lookup.index:
                flips_valid = False
                break

            key = (scenario_id, udi)

            if key not in scenario_lookup.index:
                flips_valid = False
                break

            baseline_row = baseline_lookup.loc[udi]
            scenario_row = scenario_lookup.loc[key]

            expected_activation_flip = (
                bool(baseline_row["target_condition_active_before"])
                != bool(scenario_row["target_condition_active_before"])
            )

            expected_outcome_flip = (
                baseline_row["outcome"] != scenario_row["outcome"]
            )

            expected_verification_flip = (
                bool(baseline_row["target_verified"])
                != bool(scenario_row["target_verified"])
            )

            baseline_pattern = set(
                baseline_row["newly_activated_conditions"]
            )

            scenario_pattern = set(
                scenario_row["newly_activated_conditions"]
            )

            expected_pattern_flip = (
                baseline_pattern != scenario_pattern
            )

            if (
                row.baseline_target_active
                != bool(baseline_row["target_condition_active_before"])
                or row.scenario_target_active
                != bool(scenario_row["target_condition_active_before"])
                or row.target_activation_flip
                != expected_activation_flip
                or row.baseline_outcome != baseline_row["outcome"]
                or row.scenario_outcome != scenario_row["outcome"]
                or row.outcome_flip != expected_outcome_flip
                or row.baseline_verified
                != bool(baseline_row["target_verified"])
                or row.scenario_verified
                != bool(scenario_row["target_verified"])
                or row.verification_flip
                != expected_verification_flip
                or row.cross_fault_pattern_flip
                != expected_pattern_flip
            ):
                flips_valid = False
                break

        self.check(
            "All decision-flip rows independently match record results",
            flips_valid,
        )

        self.check(
            "Decision-flip rows contain no duplicate scenario/UDI pairs",
            not self.flips.duplicated(
                subset=["scenario_id", "UDI"]
            ).any(),
        )

        self.check(
            "Decision flips cover all non-baseline scenarios",
            set(self.flips["scenario_id"])
            == set(self.scenarios["scenario_id"]) - {"BASELINE"},
        )

        self.check(
            "Every variation has 61 decision-flip comparisons",
            bool(
                (
                    self.flips.groupby("scenario_id").size() == 61
                ).all()
            ),
        )

    def validate_parameter_summary(self):
        print("\n[8] PARAMETER-LEVEL VALIDATION")

        valid = True

        parameter_lookup = self.parameters.set_index("scenario_id")

        for scenario_id, group in self.records[
            self.records["scenario_id"] != "BASELINE"
        ].groupby("scenario_id"):

            if scenario_id not in parameter_lookup.index:
                valid = False
                continue

            row = parameter_lookup.loc[scenario_id]
            expected = self.calculate_aggregate(group)

            comparisons = {
                "evaluations": expected["evaluations"],
                "target_active_before": expected["target_active_before"],
                "verified": expected["verified"],
                "verification_rate_all": expected["verification_rate"],
                "verification_rate_active_targets":
                    expected["verification_rate_active_targets"],
                "inconclusive": expected["inconclusive"],
                "rejected": expected["rejected"],
                "cross_fault_activations":
                    expected["cross_fault_activations"],
                "all_rule_indicators_cleared":
                    expected["all_rule_indicators_cleared"],
            }

            for column, expected_value in comparisons.items():
                if column not in row.index:
                    valid = False
                    continue

                if column in {
                    "evaluations",
                    "target_active_before",
                    "verified",
                    "inconclusive",
                    "rejected",
                    "cross_fault_activations",
                    "all_rule_indicators_cleared",
                }:
                    if int(row[column]) != int(expected_value):
                        valid = False
                elif not self.close(row[column], expected_value):
                    valid = False

        self.check(
            "Parameter summaries reconcile with record-level results",
            valid,
        )

        flip_counts_valid = True

        for scenario_id, group in self.flips.groupby("scenario_id"):
            if scenario_id not in parameter_lookup.index:
                flip_counts_valid = False
                continue

            row = parameter_lookup.loc[scenario_id]

            expected_counts = {
                "target_activation_flips":
                    int(group["target_activation_flip"].sum()),
                "outcome_flips":
                    int(group["outcome_flip"].sum()),
                "verification_flips":
                    int(group["verification_flip"].sum()),
                "cross_fault_pattern_flips":
                    int(group["cross_fault_pattern_flip"].sum()),
            }

            for column, expected_value in expected_counts.items():
                if int(row[column]) != expected_value:
                    flip_counts_valid = False

        self.check(
            "Parameter-level decision-flip counts match flip records",
            flip_counts_valid,
        )

        adjustments = sorted(
            round(float(value), 2)
            for value in self.parameters[
                "adjustment_percent"
            ].unique()
        )

        self.check(
            "All six adjustment levels are represented",
            adjustments == [-0.05, -0.02, -0.01, 0.01, 0.02, 0.05],
        )

        self.check(
            "All parameter variations have 61 evaluations",
            bool(
                (self.parameters["evaluations"] == 61).all()
            ),
        )

        modified_thresholds = self.parameters[
            "modified_threshold"
        ].astype(float)

        self.check(
            "Modified thresholds are positive and finite",
            bool(
                np.isfinite(modified_thresholds).all()
                and (modified_thresholds > 0).all()
            ),
        )

        threshold_math_valid = True

        for row in self.parameters.itertuples(index=False):
            expected_modified = (
                float(row.original_threshold)
                * (1.0 + float(row.adjustment_percent))
            )

            if not self.close(
                row.modified_threshold,
                expected_modified,
            ):
                threshold_math_valid = False
                break

        self.check(
            "Modified thresholds match the declared percentage changes",
            threshold_math_valid,
        )

    def validate_json_csv_agreement(self):
        print("\n[9] JSON AND CSV AGREEMENT")

        baseline = self.scenarios[
            self.scenarios["scenario_id"] == "BASELINE"
        ]

        if len(baseline) != 1:
            self.check("Unique baseline summary available", False)
            return

        baseline = baseline.iloc[0]

        json_baseline = self.metadata.get(
            "baseline_results", {}
        )

        checks = {
            "evaluations": "evaluations",
            "verified": "verified",
            "verification_rate_all": "verification_rate_all",
            "all_rule_indicators_cleared":
                "all_rule_indicators_cleared",
            "cross_fault_activations": "cross_fault_activations",
        }

        valid = True

        for json_key, csv_key in checks.items():
            if json_key not in json_baseline:
                valid = False
                continue

            if csv_key in {
                "evaluations",
                "verified",
                "all_rule_indicators_cleared",
                "cross_fault_activations",
            }:
                if int(json_baseline[json_key]) != int(baseline[csv_key]):
                    valid = False
            elif not self.close(
                json_baseline[json_key],
                baseline[csv_key],
            ):
                valid = False

        self.check(
            "JSON baseline metrics match scenario summary CSV",
            valid,
        )

        self.check(
            "JSON scenario count matches CSV",
            self.metadata["scenario_count"] == len(self.scenarios),
        )

        self.check(
            "JSON total evaluation count matches record CSV",
            self.metadata["total_evaluations"] == len(self.records),
        )

    def run(self):
        if not self.load_files():
            return False

        self.validate_metadata()
        self.validate_structure()

        try:
            self.prepare_record_data()
            self.validate_cohort()
            self.validate_record_logic()
            self.validate_baseline()
            self.validate_aggregates()
            self.validate_decision_flips()
            self.validate_parameter_summary()
            self.validate_json_csv_agreement()

        except Exception as exc:
            self.check(
                f"Validation completed without unexpected exception: {exc}",
                False,
            )

        print("\n" + "=" * 72)
        print("SPRINT 3.4 VALIDATION SUMMARY")
        print("=" * 72)

        print(f"Checks passed: {self.checks_passed}")
        print(f"Checks failed: {self.checks_failed}")

        if self.errors:
            print("\nFAILED CHECKS:")

            for error in self.errors:
                print(f"- {error}")

        success = self.checks_failed == 0

        print("\n" + "=" * 72)

        if success:
            print("SPRINT 3.4 VALIDATION: ALL CHECKS PASSED")
        else:
            print("SPRINT 3.4 VALIDATION: FAILED")

        print("=" * 72)

        return success


def main():
    validator = BoundarySensitivityValidator()
    success = validator.run()

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
