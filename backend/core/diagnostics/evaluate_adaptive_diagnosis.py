
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data/processed/ai4i_processed.csv"

MANIFEST_PATH = (
    PROJECT_ROOT / "reports/baseline/split_manifest_v2.json"
)

DEFINITIONS_PATH = (
    PROJECT_ROOT / "reports/sprint2/diagnostic_test_definitions.json"
)

PROBABILITY_PATH = (
    PROJECT_ROOT / "reports/sprint2/fault_outcome_probabilities.json"
)

INFORMATION_GAIN_PATH = (
    PROJECT_ROOT / "reports/sprint2/information_gain_results.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports/sprint2/evaluation"

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

RANDOM_REPETITIONS = 100
RANDOM_SEED = 20261220

TOLERANCE = 1e-9


# =========================================================
# GENERAL UTILITIES
# =========================================================

def read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def entropy(probabilities):
    return -sum(
        p * math.log2(p)
        for p in probabilities
        if p > 0
    )


def validate_distribution(probabilities, name):
    if set(probabilities) != set(FAULTS):
        raise ValueError(
            f"{name}: fault classes do not match."
        )

    values = list(probabilities.values())

    if any(
        not isinstance(p, (int, float))
        or isinstance(p, bool)
        or not math.isfinite(p)
        or p < 0
        or p > 1
        for p in values
    ):
        raise ValueError(
            f"{name}: invalid probability values."
        )

    if not math.isclose(
        sum(values),
        1.0,
        abs_tol=TOLERANCE
    ):
        raise ValueError(
            f"{name}: probabilities do not sum to one."
        )


# =========================================================
# DATA AND EXPERIMENT VALIDATION
# =========================================================

def load_experiment_data():

    df = pd.read_csv(DATA_PATH)

    manifest = read_json(MANIFEST_PATH)
    definitions = read_json(DEFINITIONS_PATH)
    probability_data = read_json(PROBABILITY_PATH)
    information_data = read_json(INFORMATION_GAIN_PATH)

    # Verify dataset identity.
    actual_hash = calculate_sha256(DATA_PATH)

    expected_hash = manifest["dataset_sha256"]

    if actual_hash != expected_hash:
        raise ValueError(
            "Dataset hash does not match baseline manifest."
        )

    if definitions["dataset_sha256"] != expected_hash:
        raise ValueError(
            "Diagnostic definitions use a different dataset."
        )

    # Verify that test data were not used to fit thresholds.
    methodology = definitions["methodology"]

    if methodology["test_data_used_for_threshold_fitting"]:
        raise ValueError(
            "Diagnostic thresholds were fitted using test data."
        )

    if methodology["training_cohort"] != "normal_train":
        raise ValueError(
            "Unexpected diagnostic threshold training cohort."
        )

    if definitions["diagnostic_test_count"] != 5:
        raise ValueError(
            "Expected exactly five diagnostic tests."
        )

    # Verify training and held-out cohort separation.
    train_ids = set(
        manifest["cohorts_udi"]["rca_train"]
    )

    test_ids = manifest["cohorts_udi"]["rca_test"]

    test_id_set = set(test_ids)

    if train_ids & test_id_set:
        raise ValueError(
            "RCA training and test cohorts overlap."
        )

    if len(test_ids) != 65 or len(test_id_set) != 65:
        raise ValueError(
            "Expected 65 unique RCA test records."
        )

    if df["UDI"].duplicated().any():
        raise ValueError(
            "Dataset contains duplicate UDI identifiers."
        )

    indexed = df.set_index("UDI", drop=False)

    missing_ids = test_id_set - set(indexed.index)

    if missing_ids:
        raise ValueError(
            f"Test UDI identifiers missing from dataset: "
            f"{sorted(missing_ids)}"
        )

    rca_test = indexed.loc[test_ids].copy()

    # Verify exactly one active fault label per record.
    if rca_test[FAULTS].isnull().any().any():
        raise ValueError(
            "Missing failure-mode labels in RCA test cohort."
        )

    label_counts = rca_test[FAULTS].sum(axis=1)

    if not (label_counts == 1).all():
        raise ValueError(
            "Every RCA test record must have exactly one "
            "active fault-mode label."
        )

    y_true = (
        rca_test[FAULTS]
        .idxmax(axis=1)
        .tolist()
    )

    # Load training-derived fault priors.
    priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    validate_distribution(
        priors,
        "Training fault priors"
    )

    # Validate all five diagnostic likelihood tables.
    diagnostic_tests = probability_data[
        "diagnostic_tests"
    ]

    definitions_tests = definitions["diagnostic_tests"]

    if set(diagnostic_tests) != set(definitions_tests):
        raise ValueError(
            "Diagnostic test IDs differ between artifacts."
        )

    if len(diagnostic_tests) != 5:
        raise ValueError(
            "Expected five probability tables."
        )

    for test_id in diagnostic_tests:

        test_data = diagnostic_tests[test_id]

        for fault in FAULTS:

            likelihoods = test_data[
                "outcomes"
            ][fault]["probabilities"]

            if set(likelihoods) != set(OUTCOMES):
                raise ValueError(
                    f"Invalid outcomes for {test_id}/{fault}."
                )

            values = list(likelihoods.values())

            if any(
                not isinstance(p, (int, float))
                or isinstance(p, bool)
                or not math.isfinite(p)
                or p <= 0
                or p >= 1
                for p in values
            ):
                raise ValueError(
                    f"Invalid likelihood values for "
                    f"{test_id}/{fault}."
                )

            if not math.isclose(
                sum(values),
                1.0,
                abs_tol=TOLERANCE
            ):
                raise ValueError(
                    f"Likelihoods do not sum to one for "
                    f"{test_id}/{fault}."
                )

    # Fixed order comes from the original training-derived EIG.
    fixed_order = [
        item["test_id"]
        for item in information_data["ranking"]
    ]

    if (
        len(fixed_order) != 5
        or set(fixed_order) != set(diagnostic_tests)
    ):
        raise ValueError(
            "Invalid original EIG ranking."
        )

    return {
        "df": df,
        "manifest": manifest,
        "definitions": definitions,
        "probability_data": probability_data,
        "diagnostic_tests": diagnostic_tests,
        "priors": priors,
        "fixed_order": fixed_order,
        "rca_test": rca_test,
        "y_true": y_true,
        "dataset_sha256": actual_hash,
    }


# =========================================================
# SENSOR OBSERVATION GENERATION
# =========================================================

def derive_observations(record, definitions):

    observations = {}

    for test_id, test in (
        definitions["diagnostic_tests"].items()
    ):

        value = float(record[test["feature"]])

        lower = float(test["lower_boundary"])
        upper = float(test["upper_boundary"])

        if value < lower:
            outcome = "LOW"

        elif value > upper:
            outcome = "HIGH"

        else:
            outcome = "NORMAL"

        observations[test_id] = outcome

    return observations


# =========================================================
# BAYESIAN PROBABILITY UPDATE
# =========================================================

def update_posterior(
    current_priors,
    test_id,
    observed_outcome,
    diagnostic_tests
):

    test_data = diagnostic_tests[test_id]

    numerators = {}

    for fault in FAULTS:

        likelihood = test_data[
            "outcomes"
        ][fault]["probabilities"][observed_outcome]

        numerators[fault] = (
            current_priors[fault] * likelihood
        )

    evidence_probability = sum(numerators.values())

    if evidence_probability <= 0:
        raise ValueError(
            "Observed outcome has zero evidence probability."
        )

    posterior = {
        fault: numerators[fault] / evidence_probability
        for fault in FAULTS
    }

    validate_distribution(
        posterior,
        "Updated posterior"
    )

    return posterior


# =========================================================
# EXPECTED INFORMATION GAIN
# =========================================================

def calculate_eig(
    current_priors,
    test_id,
    diagnostic_tests
):

    initial_entropy = entropy(
        [current_priors[fault] for fault in FAULTS]
    )

    test_data = diagnostic_tests[test_id]

    expected_posterior_entropy = 0.0

    for outcome in OUTCOMES:

        marginal_probability = sum(
            current_priors[fault]
            * test_data["outcomes"][fault][
                "probabilities"
            ][outcome]
            for fault in FAULTS
        )

        if marginal_probability <= 0:
            continue

        posterior = update_posterior(
            current_priors,
            test_id,
            outcome,
            diagnostic_tests
        )

        expected_posterior_entropy += (
            marginal_probability
            * entropy([
                posterior[fault]
                for fault in FAULTS
            ])
        )

    eig = initial_entropy - expected_posterior_entropy

    return max(0.0, eig)


def select_adaptive_test(
    current_priors,
    completed_tests,
    diagnostic_tests
):

    remaining_tests = (
        set(diagnostic_tests) - set(completed_tests)
    )

    if not remaining_tests:
        return None

    ranking = []

    for test_id in remaining_tests:

        eig = calculate_eig(
            current_priors,
            test_id,
            diagnostic_tests
        )

        ranking.append((test_id, eig))

    ranking.sort(
        key=lambda item: (-item[1], item[0])
    )

    return ranking[0][0]


# =========================================================
# DIAGNOSTIC PERFORMANCE METRICS
# =========================================================

def calculate_metrics(
    posterior,
    actual_fault,
    initial_entropy
):

    ranked_faults = sorted(
        FAULTS,
        key=lambda fault: (
            -posterior[fault],
            fault
        )
    )

    top1_prediction = ranked_faults[0]
    top3_predictions = ranked_faults[:3]

    current_entropy = entropy(
        [posterior[fault] for fault in FAULTS]
    )

    return {
        "top1_correct": int(
            top1_prediction == actual_fault
        ),
        "top3_correct": int(
            actual_fault in top3_predictions
        ),
        "predicted_fault": top1_prediction,
        "posterior_entropy_bits": current_entropy,
        "entropy_reduction_bits": (
            initial_entropy - current_entropy
        ),
        "maximum_posterior_probability": max(
            posterior.values()
        ),
    }


# =========================================================
# RUN ONE DIAGNOSTIC STRATEGY
# =========================================================

def run_strategy(
    udi,
    actual_fault,
    observations,
    strategy,
    initial_priors,
    diagnostic_tests,
    max_tests=5,
    fixed_order=None,
    random_order=None,
    replicate=0,
):

    current_priors = initial_priors.copy()

    initial_entropy = entropy(
        [current_priors[fault] for fault in FAULTS]
    )

    completed_tests = []
    history = []

    for step in range(1, max_tests + 1):

        # Select next test according to strategy.
        if strategy == "adaptive":

            test_id = select_adaptive_test(
                current_priors,
                completed_tests,
                diagnostic_tests
            )

        elif strategy == "fixed_order":

            test_id = fixed_order[step - 1]

        elif strategy == "random":

            test_id = random_order[step - 1]

        else:
            raise ValueError(
                f"Unknown strategy: {strategy}"
            )

        if test_id in completed_tests:
            raise ValueError(
                f"Repeated diagnostic test: {test_id}"
            )

        observed_outcome = observations[test_id]

        posterior = update_posterior(
            current_priors,
            test_id,
            observed_outcome,
            diagnostic_tests
        )

        metrics = calculate_metrics(
            posterior,
            actual_fault,
            initial_entropy
        )

        history.append({
            "UDI": int(udi),
            "strategy": strategy,
            "replicate": replicate,
            "step": step,
            "test_id": test_id,
            "observed_outcome": observed_outcome,
            **metrics,
        })

        current_priors = posterior
        completed_tests.append(test_id)

    final_metrics = history[-1]

    record_result = {
        "UDI": int(udi),
        "actual_fault": actual_fault,
        "strategy": strategy,
        "replicate": replicate,
        "tests_completed": len(completed_tests),
        "test_sequence": " -> ".join(completed_tests),
        "final_predicted_fault": (
            final_metrics["predicted_fault"]
        ),
        "final_top1_correct": (
            final_metrics["top1_correct"]
        ),
        "final_top3_correct": (
            final_metrics["top3_correct"]
        ),
        "final_entropy_bits": (
            final_metrics["posterior_entropy_bits"]
        ),
        "final_entropy_reduction_bits": (
            final_metrics["entropy_reduction_bits"]
        ),
    }

    return history, record_result


# =========================================================
# AGGREGATE EXPERIMENTAL RESULTS
# =========================================================

def build_summary(per_step_df):

    summary = []

    metric_columns = [
        "top1_correct",
        "top3_correct",
        "posterior_entropy_bits",
        "entropy_reduction_bits",
        "maximum_posterior_probability",
    ]

    grouped = per_step_df.groupby(
        ["strategy", "step"],
        sort=True
    )

    for (strategy, step), group in grouped:

        result = {
            "strategy": strategy,
            "tests_completed": int(step),
            "record_evaluations": int(len(group)),
        }

        for metric in metric_columns:

            result[f"{metric}_mean"] = float(
                group[metric].mean()
            )

            result[f"{metric}_std"] = float(
                group[metric].std(ddof=0)
            )

        summary.append(result)

    return summary


# =========================================================
# MAIN EXPERIMENT
# =========================================================

def main():

    print("=" * 68)
    print("ROOTCAUSE AI - SPRINT 2.6")
    print("ADAPTIVE DIAGNOSTIC EXPERIMENTAL EVALUATION")
    print("=" * 68)

    data = load_experiment_data()

    rca_test = data["rca_test"]
    y_true = data["y_true"]

    definitions = data["definitions"]
    diagnostic_tests = data["diagnostic_tests"]
    initial_priors = data["priors"]
    fixed_order = data["fixed_order"]

    print("\n[1/5] Experimental data validated.")

    print("Dataset hash:", data["dataset_sha256"])
    print("Held-out RCA records:", len(rca_test))
    print("Training-derived fault priors:", initial_priors)

    print("\nFixed EIG order:", " -> ".join(fixed_order))

    print("\n[2/5] Generating held-out sensor observations...")

    all_step_results = []
    all_record_results = []

    initial_entropy = entropy(
        [initial_priors[fault] for fault in FAULTS]
    )

    # Every strategy evaluates the same held-out records.
    for record_index, (_, record) in enumerate(
        rca_test.iterrows()
    ):

        udi = int(record["UDI"])
        actual_fault = y_true[record_index]

        observations = derive_observations(
            record,
            definitions
        )

        # ---------------------------------------------
        # ADAPTIVE STRATEGY
        # ---------------------------------------------

        history, record_result = run_strategy(
            udi=udi,
            actual_fault=actual_fault,
            observations=observations,
            strategy="adaptive",
            initial_priors=initial_priors,
            diagnostic_tests=diagnostic_tests,
            max_tests=5,
        )

        all_step_results.extend(history)
        all_record_results.append(record_result)

        # ---------------------------------------------
        # FIXED-ORDER STRATEGY
        # ---------------------------------------------

        history, record_result = run_strategy(
            udi=udi,
            actual_fault=actual_fault,
            observations=observations,
            strategy="fixed_order",
            initial_priors=initial_priors,
            diagnostic_tests=diagnostic_tests,
            max_tests=5,
            fixed_order=fixed_order,
        )

        all_step_results.extend(history)
        all_record_results.append(record_result)

        # ---------------------------------------------
        # RANDOM STRATEGY
        # ---------------------------------------------

        for replicate in range(RANDOM_REPETITIONS):

            seed = (
                RANDOM_SEED
                + udi * 1000
                + replicate
            )

            rng = random.Random(seed)

            random_order = list(diagnostic_tests.keys())
            rng.shuffle(random_order)

            history, record_result = run_strategy(
                udi=udi,
                actual_fault=actual_fault,
                observations=observations,
                strategy="random",
                initial_priors=initial_priors,
                diagnostic_tests=diagnostic_tests,
                max_tests=5,
                random_order=random_order,
                replicate=replicate,
            )

            all_step_results.extend(history)
            all_record_results.append(record_result)

        if (record_index + 1) % 10 == 0:
            print(
                f"Processed {record_index + 1}/"
                f"{len(rca_test)} held-out records."
            )

    print("\n[3/5] Building evaluation tables...")

    per_step_df = pd.DataFrame(all_step_results)
    per_record_df = pd.DataFrame(all_record_results)

    # The random strategy has 100 runs per record.
    # Adaptive and fixed-order have one run per record.

    if len(per_step_df) != (
        65 * 102 * 5
    ):
        raise ValueError(
            "Unexpected number of per-step evaluations."
        )

    if len(per_record_df) != (
        65 * 102
    ):
        raise ValueError(
            "Unexpected number of record-level evaluations."
        )

    summary = build_summary(per_step_df)

    print("\n[4/5] Saving experimental results...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    per_step_path = OUTPUT_DIR / "per_step_metrics.csv"
    per_record_path = OUTPUT_DIR / "per_record_results.csv"
    summary_path = OUTPUT_DIR / "experimental_summary.json"

    per_step_df.to_csv(
        per_step_path,
        index=False
    )

    per_record_df.to_csv(
        per_record_path,
        index=False
    )

    # Include class distribution for transparent reporting.
    class_distribution = (
        pd.Series(y_true)
        .value_counts()
        .reindex(FAULTS, fill_value=0)
        .to_dict()
    )

    results = {
        "experiment": (
            "Sprint 2.6 - Adaptive Diagnostic Evaluation"
        ),
        "dataset_sha256": data["dataset_sha256"],
        "evaluation_records": len(rca_test),
        "fault_class_distribution": {
            fault: int(count)
            for fault, count in class_distribution.items()
        },
        "initial_entropy_bits": initial_entropy,
        "strategies": {
            "adaptive": (
                "Recalculate expected information gain "
                "after every observation."
            ),
            "fixed_order": {
                "method": "Original training-derived EIG ranking",
                "order": fixed_order,
            },
            "random": {
                "method": "Random permutation of unused tests",
                "repetitions_per_record": RANDOM_REPETITIONS,
                "seed_base": RANDOM_SEED,
            },
        },
        "experimental_protocol": {
            "test_records_used_for_model_fitting": False,
            "test_records_used_for_prior_estimation": False,
            "test_records_used_for_likelihood_estimation": False,
            "test_records_used_for_threshold_fitting": False,
            "actual_labels_used_for_selection": False,
            "actual_labels_used_for_bayesian_updates": False,
            "observations_derived_from_actual_sensor_values": True,
            "threshold_method": (
                "Normal training 10th and 90th percentiles"
            ),
            "bayesian_assumption": (
                "Conditional independence of diagnostic "
                "outcomes given the fault hypothesis."
            ),
            "random_seed_base": RANDOM_SEED,
        },
        "summary_by_strategy_and_test_budget": summary,
        "output_files": {
            "per_step_metrics": str(per_step_path),
            "per_record_results": str(per_record_path),
        },
    }

    summary_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print("\n[5/5] Evaluation completed successfully.")

    print("\nEVALUATION COUNTS")
    print("-" * 50)

    print("Adaptive runs:", 65)
    print("Fixed-order runs:", 65)
    print(
        "Random runs:",
        65 * RANDOM_REPETITIONS
    )

    print(
        "Total diagnostic trajectories:",
        65 * (2 + RANDOM_REPETITIONS)
    )

    print(
        "Total per-step evaluations:",
        len(per_step_df)
    )

    print("\nSUMMARY BY STRATEGY AND TEST BUDGET")
    print("-" * 68)

    summary_df = pd.DataFrame(summary)

    display_columns = [
        "strategy",
        "tests_completed",
        "top1_correct_mean",
        "top3_correct_mean",
        "posterior_entropy_bits_mean",
        "entropy_reduction_bits_mean",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nOUTPUT FILES")
    print("-" * 50)
    print(summary_path)
    print(per_step_path)
    print(per_record_path)

    print("\nSPRINT 2.6 EXPERIMENTAL EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
