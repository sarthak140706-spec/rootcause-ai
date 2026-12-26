from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "reports" / "sprint5"

EXPECTED_DATASET_SHA256 = (
    "4dc799b6883b14b6950d186bf4ed17b56b42adb1bace0113d54bdcd51e5fea3f"
)

SOURCES = {
    "sprint2": ROOT / "reports/sprint2/evaluation/experimental_summary.json",
    "missing_telemetry": ROOT / "reports/sprint4/missing_telemetry/missing_telemetry_summary.csv",
    "gaussian_noise": ROOT / "reports/sprint4/sensor_noise/sensor_noise_summary.csv",
    "random_replacement": ROOT / "reports/sprint4/unreliable_telemetry/replacement_contamination_summary.csv",
    "intervention": ROOT / "reports/sprint3/intervention_evaluation/intervention_summary.json",
}

DIAGNOSTIC_COLUMNS = [
    "sprint",
    "experiment",
    "dataset_sha256",
    "cohort",
    "strategy",
    "budget_type",
    "budget",
    "condition_type",
    "condition_level",
    "evaluation_records",
    "record_evaluations",
    "top1_accuracy",
    "top1_accuracy_std",
    "top3_accuracy",
    "top3_accuracy_std",
    "macro_f1",
    "posterior_entropy_bits",
    "posterior_entropy_bits_std",
    "entropy_reduction_bits",
    "entropy_reduction_bits_std",
    "maximum_posterior_probability",
    "maximum_posterior_probability_std",
    "mean_resource_consumed",
    "mean_budget_utilization",
    "mean_tests_completed",
    "mean_available_tests",
    "no_test_trajectory_rate",
    "mean_corruption_count",
    "mean_corruption_rate",
    "mean_clipping_count",
    "source_artifact",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_sources() -> dict:
    print("\n[1/6] VERIFYING SOURCE ARTIFACTS")

    hashes = {}

    for name, path in SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing source artifact: {path}")

        hashes[name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

        print(f"PASS: {name} | {path.name}")

    sprint2 = load_json(SOURCES["sprint2"])
    intervention = load_json(SOURCES["intervention"])

    for name, data in [
        ("Sprint 2", sprint2),
        ("Sprint 3 intervention", intervention),
    ]:
        actual_hash = data.get("dataset_sha256")
        if actual_hash != EXPECTED_DATASET_SHA256:
            raise ValueError(
                f"{name} dataset hash mismatch: {actual_hash}"
            )

    return hashes


def build_sprint2_rows() -> list[dict]:
    print("\n[2/6] NORMALIZING SPRINT 2")

    data = load_json(SOURCES["sprint2"])
    source_rows = data["summary_by_strategy_and_test_budget"]

    rows = []

    for item in source_rows:
        rows.append({
            "sprint": 2,
            "experiment": "information_gain_selection",
            "dataset_sha256": data["dataset_sha256"],
            "cohort": "rca_test",
            "strategy": item["strategy"],
            "budget_type": "number_of_tests",
            "budget": item["tests_completed"],
            "condition_type": "baseline",
            "condition_level": 0.0,
            "evaluation_records": data["evaluation_records"],
            "record_evaluations": item["record_evaluations"],
            "top1_accuracy": item["top1_correct_mean"],
            "top1_accuracy_std": item["top1_correct_std"],
            "top3_accuracy": item["top3_correct_mean"],
            "top3_accuracy_std": item["top3_correct_std"],
            "macro_f1": None,
            "posterior_entropy_bits": item["posterior_entropy_bits_mean"],
            "posterior_entropy_bits_std": item["posterior_entropy_bits_std"],
            "entropy_reduction_bits": item["entropy_reduction_bits_mean"],
            "entropy_reduction_bits_std": item["entropy_reduction_bits_std"],
            "maximum_posterior_probability": item["maximum_posterior_probability_mean"],
            "maximum_posterior_probability_std": item["maximum_posterior_probability_std"],
            "mean_resource_consumed": None,
            "mean_budget_utilization": None,
            "mean_tests_completed": item["tests_completed"],
            "mean_available_tests": None,
            "no_test_trajectory_rate": None,
            "mean_corruption_count": None,
            "mean_corruption_rate": None,
            "mean_clipping_count": None,
            "source_artifact": SOURCES["sprint2"].relative_to(ROOT).as_posix(),
        })

    if len(rows) != 15:
        raise AssertionError(f"Sprint 2 expected 15 rows, got {len(rows)}")

    print(f"PASS: {len(rows)} Sprint 2 rows")
    return rows


def build_sprint4_rows() -> list[dict]:
    print("\n[3/6] NORMALIZING SPRINT 4")

    specifications = [
        ("missing_telemetry", "missing_telemetry", "missingness_rate"),
        ("gaussian_noise", "gaussian_noise", "condition_level"),
        ("random_replacement", "random_replacement", "condition_level"),
    ]

    rows = []

    for source_name, condition_type, level_column in specifications:
        path = SOURCES[source_name]
        df = pd.read_csv(path)

        if level_column not in df.columns:
            raise ValueError(
                f"{source_name}: expected condition column {level_column}"
            )

        if df.isna().any().any():
            raise ValueError(f"{source_name}: unexpected missing values")

        for record in df.to_dict(orient="records"):
            rows.append({
                "sprint": 4,
                "experiment": source_name,
                "dataset_sha256": EXPECTED_DATASET_SHA256,
                "cohort": "rca_test",
                "strategy": record["strategy"],
                "budget_type": "normalized_resource_units",
                "budget": record["resource_budget"],
                "condition_type": condition_type,
                "condition_level": record[level_column],
                "evaluation_records": 65,
                "record_evaluations": record["record_evaluations"],
                "top1_accuracy": record["top1_accuracy"],
                "top1_accuracy_std": None,
                "top3_accuracy": record["top3_accuracy"],
                "top3_accuracy_std": None,
                "macro_f1": record["macro_f1"],
                "posterior_entropy_bits": record["mean_posterior_entropy_bits"],
                "posterior_entropy_bits_std": None,
                "entropy_reduction_bits": record["mean_entropy_reduction_bits"],
                "entropy_reduction_bits_std": None,
                "maximum_posterior_probability": None,
                "maximum_posterior_probability_std": None,
                "mean_resource_consumed": record["mean_resource_consumed"],
                "mean_budget_utilization": record["mean_budget_utilization"],
                "mean_tests_completed": record["mean_tests_completed"],
                "mean_available_tests": record.get("mean_available_tests"),
                "no_test_trajectory_rate": record.get("no_test_trajectory_rate"),
                "mean_corruption_count": record.get("mean_corruption_count"),
                "mean_corruption_rate": record.get("mean_corruption_rate"),
                "mean_clipping_count": record.get("mean_clipping_count"),
                "source_artifact": path.relative_to(ROOT).as_posix(),
            })

        print(
            f"PASS: {source_name} | {len(df)} rows | "
            f"{df['strategy'].nunique()} strategies"
        )

    if len(rows) != 256:
        raise AssertionError(f"Sprint 4 expected 256 rows, got {len(rows)}")

    return rows


def build_intervention_rows() -> tuple[list[dict], dict]:
    print("\n[4/6] NORMALIZING SPRINT 3 INTERVENTION RESULTS")

    data = load_json(SOURCES["intervention"])
    overall = data["overall"]

    rows = [{
        "scope": "overall",
        "fault": "ALL_SUPPORTED",
        "records": data["supported_intervention_records"],
        "verified": overall["target_verified"],
        "verification_rate": overall["target_verification_rate"],
        "all_rule_indicators_cleared": overall["all_rule_indicators_cleared"],
        "system_rule_indicator_clearance_rate": overall["system_rule_indicator_clearance_rate"],
        "newly_activated_cross_conditions": overall["newly_activated_cross_conditions"],
    }]

    for fault, result in data["per_fault"].items():
        rows.append({
            "scope": "per_fault",
            "fault": fault,
            "records": result["records"],
            "verified": result["verified"],
            "verification_rate": result["verification_rate"],
            "all_rule_indicators_cleared": result["all_rule_indicators_cleared"],
            "system_rule_indicator_clearance_rate": result["system_rule_indicator_clearance_rate"],
            "newly_activated_cross_conditions": None,
        })

    if len(rows) != 5:
        raise AssertionError(f"Expected 5 intervention rows, got {len(rows)}")

    print(f"PASS: {len(rows)} intervention rows")
    return rows, data


def main() -> None:
    print("=" * 76)
    print("SPRINT 5.2 - INTEGRATED EXPERIMENTAL EVALUATION")
    print("=" * 76)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_hashes = verify_sources()
    sprint2_rows = build_sprint2_rows()
    sprint4_rows = build_sprint4_rows()
    intervention_rows, intervention_data = build_intervention_rows()

    print("\n[5/6] VALIDATING AND WRITING INTEGRATED DATASETS")

    diagnostic_rows = sprint2_rows + sprint4_rows
    diagnostic_df = pd.DataFrame(diagnostic_rows, columns=DIAGNOSTIC_COLUMNS)

    if len(diagnostic_df) != 271:
        raise AssertionError(
            f"Expected 271 diagnostic rows, got {len(diagnostic_df)}"
        )

    if diagnostic_df.duplicated(
        subset=[
            "sprint", "experiment", "strategy",
            "budget_type", "budget", "condition_type", "condition_level"
        ]
    ).any():
        raise AssertionError("Duplicate diagnostic experiment keys detected")

    intervention_df = pd.DataFrame(intervention_rows)

    diagnostic_path = OUTPUT_DIR / "integrated_diagnostic_performance.csv"
    intervention_path = OUTPUT_DIR / "integrated_intervention_verification.csv"

    diagnostic_df.to_csv(diagnostic_path, index=False, na_rep="")
    intervention_df.to_csv(intervention_path, index=False, na_rep="")

    # Read back the outputs to verify that they were written correctly.
    diagnostic_check = pd.read_csv(diagnostic_path)
    intervention_check = pd.read_csv(intervention_path)

    if len(diagnostic_check) != 271 or len(intervention_check) != 5:
        raise AssertionError("Output read-back row-count verification failed")

    print(f"PASS: Diagnostic dataset = {len(diagnostic_check)} rows")
    print(f"PASS: Intervention dataset = {len(intervention_check)} rows")

    print("\n[6/6] WRITING EVALUATION MANIFEST")

    manifest = {
        "sprint": "5.2",
        "title": "Integrated Experimental Evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "dataset": {
            "name": "AI4I 2020 Predictive Maintenance Dataset",
            "sha256": EXPECTED_DATASET_SHA256,
            "evaluation_cohort": "rca_test",
            "evaluation_records": 65,
        },
        "source_artifacts": source_hashes,
        "outputs": {
            "integrated_diagnostic_performance.csv": {
                "rows": len(diagnostic_check),
                "sprint2_rows": len(sprint2_rows),
                "sprint4_rows": len(sprint4_rows),
                "sha256": sha256_file(diagnostic_path),
            },
            "integrated_intervention_verification.csv": {
                "rows": len(intervention_check),
                "sha256": sha256_file(intervention_path),
            },
        },
        "normalization": {
            "sprint2_budget": "Number of diagnostic tests completed.",
            "sprint4_budget": "Synthetic normalized resource units.",
            "missing_telemetry_condition_type": "missing_telemetry",
            "gaussian_noise_condition_type": "gaussian_noise",
            "random_replacement_condition_type": "random_replacement",
            "missing_telemetry_level_source_column": "missingness_rate",
            "other_condition_level_source_column": "condition_level",
            "unavailable_metrics": "Preserved as null; no values imputed.",
        },
        "metric_interpretation": {
            "top1_accuracy": "Mean proportion of held-out records with correct top-1 fault prediction.",
            "top3_accuracy": "Mean proportion of held-out records with the true fault among the top three predictions.",
            "macro_f1": "Macro-averaged F1 score as reported by the source experiment.",
            "posterior_entropy_bits": "Mean posterior entropy in bits.",
            "entropy_reduction_bits": "Mean reduction in posterior entropy in bits.",
            "record_evaluations": (
                "Number of record-level simulation evaluations. "
                "Repeated evaluations are not independent machines."
            ),
        },
        "intervention_evaluation": {
            "oracle_conditioned_intervention_assignment": intervention_data[
                "oracle_conditioned_intervention_assignment"
            ],
            "end_to_end_diagnostic_accuracy_evaluated": intervention_data[
                "end_to_end_diagnostic_accuracy_evaluated"
            ],
            "research_only": intervention_data["research_only"],
            "limitations": intervention_data["limitations"],
        },
        "evaluation_policy": [
            "Sprint 2 and Sprint 4 diagnostic results are retained as separate experiments.",
            "Different budget types are not treated as directly interchangeable.",
            "Sprint 3 intervention verification is kept separate from diagnostic prediction metrics.",
            "Repeated stochastic simulations on the same held-out records are not independent machine observations.",
            "No source experiment files are modified by this integration script.",
            "No missing metric values are estimated or imputed.",
        ],
        "limitations": [
            "The held-out evaluation cohort contains 65 records.",
            "Sprint 4 uses repeated stochastic simulations on the same held-out records.",
            "Synthetic corruption conditions do not represent every real-world sensor failure.",
            "Resource costs are synthetic normalized units.",
            "Conditional independence assumptions remain in the Bayesian diagnostic model.",
            "Sprint 3 interventions are synthetic rule-based simulations, not physical machine interventions.",
            "Sprint 3 intervention assignment is oracle-conditioned on ground-truth labels.",
        ],
        "validation": {
            "source_artifacts_present": True,
            "source_dataset_hashes_verified": True,
            "diagnostic_expected_rows": 271,
            "diagnostic_actual_rows": len(diagnostic_check),
            "intervention_expected_rows": 5,
            "intervention_actual_rows": len(intervention_check),
            "diagnostic_duplicate_keys": 0,
            "output_readback_verified": True,
        },
    }

    manifest_path = OUTPUT_DIR / "evaluation_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print("\n" + "=" * 76)
    print("SPRINT 5.2 - INTEGRATION COMPLETE")
    print("=" * 76)
    print(f"Diagnostic rows: {len(diagnostic_check)}")
    print(f"Intervention rows: {len(intervention_check)}")
    print(f"Manifest: {manifest_path.relative_to(ROOT)}")
    print("\nGenerated files:")
    print(diagnostic_path)
    print(intervention_path)
    print(manifest_path)


if __name__ == "__main__":
    main()

