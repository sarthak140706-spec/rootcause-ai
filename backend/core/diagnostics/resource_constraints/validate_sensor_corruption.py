
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
)

from backend.core.diagnostics.resource_constraints.resource_aware_selector import (
    ResourceAwareSelector,
)


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[4]

DATA = ROOT / "data/processed/ai4i_processed.csv"
MANIFEST = ROOT / "reports/baseline/split_manifest_v2.json"
DEFINITIONS = ROOT / "reports/sprint2/diagnostic_test_definitions.json"
PROBABILITIES = ROOT / "reports/sprint2/fault_outcome_probabilities.json"
COSTS = ROOT / "reports/sprint4/resource_cost_model.json"
CONFIG = ROOT / "reports/sprint4/sensor_corruption_model.json"

NOISE_DIR = ROOT / "reports/sprint4/sensor_noise"
REPLACEMENT_DIR = ROOT / "reports/sprint4/unreliable_telemetry"

FAULTS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TESTS = ["T1", "T2", "T3", "T4", "T5"]
OUTCOMES = ["LOW", "NORMAL", "HIGH"]

FEATURES = {
    "T1": "Air temperature [K]",
    "T2": "Process temperature [K]",
    "T3": "Rotational speed [rpm]",
    "T4": "Torque [Nm]",
    "T5": "Tool wear [min]",
}

STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

BUDGETS = [2, 3, 5, 7]

GAUSSIAN_LEVELS = [0.0, 0.10, 0.25, 0.50, 1.0]
REPLACEMENT_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]

REPETITIONS = 100
SEED_BASE = 20261223
TOL = 1e-9

# Performance controls.
CHECK_PROGRESS_INTERVAL = 100_000

_CHECK_COUNT = 0
_EIG_CACHE = {}


# =========================================================
# BASIC UTILITIES
# =========================================================

def read_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def check(condition, message):

    global _CHECK_COUNT

    _CHECK_COUNT += 1

    if not condition:

        raise AssertionError(
            f"VALIDATION FAILED: {message}"
        )

    if _CHECK_COUNT % CHECK_PROGRESS_INTERVAL == 0:

        print(
            f"Validation checks completed: {_CHECK_COUNT:,}",
            flush=True,
        )


def close(a, b, tolerance=TOL):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


def validate_distribution(probabilities):

    check(
        set(probabilities) == set(FAULTS),
        "Probability distribution contains exactly five faults",
    )

    values = list(probabilities.values())

    check(
        all(
            math.isfinite(float(x))
            and 0 <= float(x) <= 1
            for x in values
        ),
        "Probability values are finite and within [0,1]",
    )

    check(
        close(sum(values), 1.0),
        "Probability distribution sums to one",
    )


def entropy(probabilities):

    result = 0.0

    for value in probabilities.values():

        if value > 0:

            result -= value * math.log2(value)

    return result


# =========================================================
# INDEPENDENT INFORMATION GAIN
# =========================================================

def independent_eig(priors, test_id, probability_data):

    # Priors are immutable dictionaries during one validation run.
    # Exact floating-point tuples are used as cache keys.

    cache_key = (
        test_id,
        tuple(
            float(priors[fault])
            for fault in FAULTS
        ),
    )

    if cache_key in _EIG_CACHE:

        result = _EIG_CACHE[cache_key]

    else:

        initial_entropy = entropy(priors)

        likelihoods = probability_data[
            "diagnostic_tests"
        ][test_id]["outcomes"]

        expected_entropy = 0.0

        for outcome in OUTCOMES:

            probability_outcome = sum(
                priors[fault]
                * likelihoods[fault]["probabilities"][outcome]
                for fault in FAULTS
            )

            if probability_outcome <= 0:
                continue

            posterior = {}

            for fault in FAULTS:

                posterior[fault] = (
                    priors[fault]
                    * likelihoods[fault]["probabilities"][outcome]
                    / probability_outcome
                )

            expected_entropy += (
                probability_outcome
                * entropy(posterior)
            )

        result = initial_entropy - expected_entropy

        if result < 0 and result > -1e-10:
            result = 0.0

        _EIG_CACHE[cache_key] = result

    # Keep the independent non-negative EIG assertion,
    # but do not print a message for every cache lookup.

    check(
        math.isfinite(result) and result >= 0,
        f"Non-negative finite EIG for {test_id}",
    )

    return result


# =========================================================
# INDEPENDENT SEED RECONSTRUCTION
# =========================================================

def realization_seed(
    experiment_index,
    level_index,
    udi,
    repetition,
):

    return (
        SEED_BASE
        + experiment_index * 1_000_000_000
        + level_index * 100_000_000
        + int(udi) * 100
        + repetition
    )


def selection_seed(
    seed,
    budget,
    strategy_index,
):

    return (
        seed
        + 10_000_000_000
        + budget * 10_000
        + strategy_index * 1_000
    )


# =========================================================
# INDEPENDENT MEASUREMENT RECONSTRUCTION
# =========================================================

def reconstruct_gaussian(
    record,
    multiplier,
    configuration,
    seed,
):

    rng = np.random.default_rng(seed)

    observed = record.copy()

    affected = 0
    clipped = 0

    for test_id in TESTS:

        feature = FEATURES[test_id]

        sigma = float(
            configuration["sensor_definitions"][test_id][
                "standard_deviation_ddof_1"
            ]
        )

        noise = float(
            rng.normal(
                loc=0.0,
                scale=sigma * multiplier,
            )
        )

        value = float(record[feature]) + noise

        if value < 0:

            value = 0.0
            clipped += 1

        if multiplier > 0:
            affected += 1

        observed[feature] = value

    return observed, affected, clipped


def reconstruct_replacement(
    record,
    probability,
    normal_train,
    seed,
):

    rng = np.random.default_rng(seed)

    observed = record.copy()

    replaced = 0

    # Precompute the same empirical training distributions.
    # Their order is preserved from normal_train.

    for test_id in TESTS:

        feature = FEATURES[test_id]

        decision = rng.random()

        if decision >= probability:
            continue

        values = normal_train[
            feature
        ].to_numpy(dtype=float)

        index = int(
            rng.integers(
                low=0,
                high=len(values),
            )
        )

        observed[feature] = float(values[index])

        replaced += 1

    return observed, replaced, 0


# =========================================================
# OBSERVATION AND BAYESIAN UPDATE
# =========================================================

def observation(record, test_id, definitions):

    feature = FEATURES[test_id]

    value = float(record[feature])

    definition = definitions[
        "diagnostic_tests"
    ][test_id]

    lower = float(definition["lower_boundary"])
    upper = float(definition["upper_boundary"])

    if value < lower:
        return "LOW"

    if value > upper:
        return "HIGH"

    return "NORMAL"


def bayesian_update(
    priors,
    test_id,
    outcome,
    probability_data,
):

    likelihoods = probability_data[
        "diagnostic_tests"
    ][test_id]["outcomes"]

    unnormalized = {
        fault: (
            priors[fault]
            * likelihoods[fault]["probabilities"][outcome]
        )
        for fault in FAULTS
    }

    denominator = sum(unnormalized.values())

    # This is an internal invariant. Do not print a PASS
    # message for every Bayesian update.

    if (
        not math.isfinite(denominator)
        or denominator <= 0
    ):

        raise AssertionError(
            f"Invalid Bayesian evidence for {test_id}/{outcome}"
        )

    posterior = {
        fault: unnormalized[fault] / denominator
        for fault in FAULTS
    }

    # Verify normalization without producing repetitive output.

    posterior_sum = sum(posterior.values())

    if not math.isclose(
        posterior_sum,
        1.0,
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):

        raise AssertionError(
            f"Posterior normalization failed for {test_id}"
        )

    return posterior


# =========================================================
# INDEPENDENT STRATEGY SELECTION
# =========================================================

def select_test(
    strategy,
    priors,
    completed,
    remaining,
    probability_data,
    costs,
    fixed_ranking,
    rng,
):

    affordable = [
        test_id
        for test_id in TESTS
        if (
            test_id not in completed
            and costs[test_id] <= remaining
        )
    ]

    if not affordable:
        return None

    # Independently calculate/check EIG for every affordable
    # test, matching the selector's evaluation behaviour.

    eig = {
        test_id: independent_eig(
            priors,
            test_id,
            probability_data,
        )
        for test_id in affordable
    }

    if strategy == "adaptive_cost_aware":

        return max(
            affordable,
            key=lambda test_id: (
                eig[test_id] / costs[test_id],
                eig[test_id],
                -TESTS.index(test_id),
            ),
        )

    if strategy == "adaptive_eig_only":

        return max(
            affordable,
            key=lambda test_id: (
                eig[test_id],
                -TESTS.index(test_id),
            ),
        )

    if strategy == "fixed_cost_aware":

        for test_id in fixed_ranking:

            if test_id in affordable:
                return test_id

    if strategy == "random_feasible":

        if rng is None:

            raise ValueError(
                "random_feasible requires an explicit random.Random instance."
            )

        return rng.choice(sorted(affordable))

    raise ValueError(
        f"Unknown strategy: {strategy}"
    )


# =========================================================
# INDEPENDENT DIAGNOSIS REPLAY
# =========================================================

def replay_diagnosis(
    record,
    actual_fault,
    strategy,
    budget,
    random_seed,
    probability_data,
    definitions,
    priors,
    costs,
    fixed_ranking,
):

    current = priors.copy()

    remaining = budget

    completed = []

    rng = random.Random(random_seed)

    initial_entropy = entropy(priors)

    # A maximum of five unique tests can be completed.
    # This loop is therefore strictly bounded.

    for _ in range(len(TESTS)):

        selected = select_test(
            strategy=strategy,
            priors=current,
            completed=completed,
            remaining=remaining,
            probability_data=probability_data,
            costs=costs,
            fixed_ranking=fixed_ranking,
            rng=rng,
        )

        if selected is None:
            break

        if selected in completed:

            raise AssertionError(
                f"Duplicate test selected: {selected}"
            )

        cost = costs[selected]

        if cost > remaining:

            raise AssertionError(
                f"Selected test exceeds remaining budget: {selected}"
            )

        outcome = observation(
            record,
            selected,
            definitions,
        )

        current = bayesian_update(
            current,
            selected,
            outcome,
            probability_data,
        )

        remaining -= cost

        completed.append(selected)

    else:

        # If all five tests were selected, no further selection
        # should be possible.

        if len(completed) != len(TESTS):

            raise AssertionError(
                "Diagnosis replay exceeded its bounded test count."
            )

    ranked = sorted(
        FAULTS,
        key=lambda fault: (-current[fault], fault),
    )

    final_entropy = entropy(current)

    consumed = budget - remaining

    return {
        "predicted_fault": ranked[0],
        "top1_correct": int(ranked[0] == actual_fault),
        "top3_correct": int(actual_fault in ranked[:3]),
        "posterior_entropy_bits": final_entropy,
        "entropy_reduction_bits": initial_entropy - final_entropy,
        "maximum_posterior_probability": max(current.values()),
        "completed_test_count": len(completed),
        "completed_tests": ",".join(completed),
        "test_sequence": " -> ".join(completed),
        "resource_consumed": consumed,
        "remaining_budget": remaining,
        "budget_utilization": consumed / budget,
        "posterior_TWF": current["TWF"],
        "posterior_HDF": current["HDF"],
        "posterior_PWF": current["PWF"],
        "posterior_OSF": current["OSF"],
        "posterior_RNF": current["RNF"],
    }


# =========================================================
# EXPECTED AGGREGATE METRICS
# =========================================================

def reconstruct_summary(df):

    rows = []

    keys = [
        "condition_type",
        "condition_level",
        "resource_budget",
        "strategy",
    ]

    for group_key, group in df.groupby(keys, sort=True):

        condition_type, level, budget, strategy = group_key

        macro_f1 = f1_score(
            group["actual_fault"],
            group["predicted_fault"],
            labels=FAULTS,
            average="macro",
            zero_division=0,
        )

        rows.append({

            "condition_type": condition_type,

            "condition_level": float(level),

            "resource_budget": int(budget),

            "strategy": strategy,

            "record_evaluations": len(group),

            "top1_accuracy": group["top1_correct"].mean(),

            "top3_accuracy": group["top3_correct"].mean(),

            "macro_f1": macro_f1,

            "mean_posterior_entropy_bits": (
                group["posterior_entropy_bits"].mean()
            ),

            "mean_entropy_reduction_bits": (
                group["entropy_reduction_bits"].mean()
            ),

            "mean_resource_consumed": (
                group["resource_consumed"].mean()
            ),

            "mean_budget_utilization": (
                group["budget_utilization"].mean()
            ),

            "mean_tests_completed": (
                group["completed_test_count"].mean()
            ),

            "mean_corruption_count": (
                group["measurement_corruption_count"].mean()
            ),

            "mean_corruption_rate": (
                group["measurement_corruption_rate"].mean()
            ),

            "mean_clipping_count": (
                group["negative_value_clipping_count"].mean()
            ),
        })

    return pd.DataFrame(rows)


def reconstruct_per_class(df):

    rows = []

    keys = [
        "condition_type",
        "condition_level",
        "resource_budget",
        "strategy",
    ]

    for group_key, group in df.groupby(keys, sort=True):

        condition_type, level, budget, strategy = group_key

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                group["actual_fault"],
                group["predicted_fault"],
                labels=FAULTS,
                zero_division=0,
            )
        )

        for i, fault in enumerate(FAULTS):

            rows.append({

                "condition_type": condition_type,

                "condition_level": float(level),

                "resource_budget": int(budget),

                "strategy": strategy,

                "fault": fault,

                "precision": precision[i],

                "recall": recall[i],

                "f1": f1[i],

                "support": int(support[i]),
            })

    return pd.DataFrame(rows)


# =========================================================
# LOAD FROZEN DATA
# =========================================================

def load_inputs():

    print("\n[1] LOADING AND VERIFYING INPUTS")

    df = pd.read_csv(DATA)

    manifest = read_json(MANIFEST)

    definitions = read_json(DEFINITIONS)

    probability_data = read_json(PROBABILITIES)

    cost_model = read_json(COSTS)

    configuration = read_json(CONFIG)

    digest = sha256(DATA)

    for source in [
        manifest,
        definitions,
        cost_model,
        configuration,
    ]:

        check(
            source["dataset_sha256"] == digest,
            "Dataset hash matches frozen artifact",
        )

    normal_udi = manifest[
        "cohorts_udi"
    ]["normal_train"]

    test_udi = manifest[
        "cohorts_udi"
    ]["rca_test"]

    normal_train = df[
        df["UDI"].isin(normal_udi)
    ].copy()

    rca_test = (
        df[df["UDI"].isin(test_udi)]
        .copy()
        .sort_values("UDI")
        .reset_index(drop=True)
    )

    check(
        len(normal_train) == 7714,
        "Exact normal_train cohort",
    )

    check(
        len(rca_test) == 65,
        "Exact rca_test cohort",
    )

    check(
        not set(normal_udi).intersection(set(test_udi)),
        "Training and held-out UDI sets do not overlap",
    )

    labels = []

    for _, record in rca_test.iterrows():

        active = [
            fault
            for fault in FAULTS
            if int(record[fault]) == 1
        ]

        check(
            len(active) == 1,
            f"UDI {int(record['UDI'])} has exactly one fault label",
        )

        labels.append(active[0])

    priors = probability_data[
        "training_metadata"
    ]["fault_priors"]

    validate_distribution(priors)

    costs = {

        test_id: int(
            cost_model["cost_model"]["test_costs"][
                test_id
            ]["cost_units"]
        )

        for test_id in TESTS
    }

    initial_eig = {

        test_id: independent_eig(
            priors,
            test_id,
            probability_data,
        )

        for test_id in TESTS
    }

    fixed_ranking = sorted(
        TESTS,
        key=lambda test_id: (
            -initial_eig[test_id] / costs[test_id],
            test_id,
        ),
    )

    selector = ResourceAwareSelector(
        probability_data,
        cost_model,
    )

    check(
        fixed_ranking == selector.fixed_cost_ranking,
        "Independent fixed ranking matches frozen selector",
    )

    print("\nInput verification complete.")

    print("Dataset SHA256:", digest)

    print("Normal training records:", len(normal_train))

    print("Held-out RCA records:", len(rca_test))

    print("Initial fixed ranking:", fixed_ranking)

    return {

        "df": df,

        "normal_train": normal_train,

        "rca_test": rca_test,

        "labels": labels,

        "definitions": definitions,

        "probabilities": probability_data,

        "configuration": configuration,

        "priors": priors,

        "costs": costs,

        "fixed_ranking": fixed_ranking,

        "hash": digest,
    }


# =========================================================
# VALIDATE ONE EXPERIMENT
# =========================================================

def validate_experiment(
    data,
    experiment_type,
    levels,
    experiment_index,
):

    print("\n" + "=" * 72)

    print(
        "INDEPENDENT VALIDATION:",
        experiment_type.upper(),
    )

    print("=" * 72)

    if experiment_type == "gaussian_noise":

        directory = NOISE_DIR

        prefix = "sensor_noise"

    else:

        directory = REPLACEMENT_DIR

        prefix = "replacement_contamination"

    record_path = (
        directory / f"{prefix}_record_results.csv.gz"
    )

    summary_path = (
        directory / f"{prefix}_summary.csv"
    )

    class_path = (
        directory / f"{prefix}_per_class.csv"
    )

    metadata_path = (
        directory / f"{prefix}_metadata.json"
    )

    for path in [
        record_path,
        summary_path,
        class_path,
        metadata_path,
    ]:

        check(
            path.exists(),
            f"Output exists: {path.name}",
        )

    print("\nLoading experiment outputs...")

    observed_results = pd.read_csv(record_path)

    stored_summary = pd.read_csv(summary_path)

    stored_class = pd.read_csv(class_path)

    metadata = read_json(metadata_path)

    expected_realizations = (
        len(levels) * 65 * REPETITIONS
    )

    expected_trajectories = (
        expected_realizations * 16
    )

    check(
        len(observed_results) == expected_trajectories,
        "Exact trajectory count",
    )

    check(
        len(stored_summary) == len(levels) * 16,
        "Exact summary group count",
    )

    check(
        len(stored_class) == len(levels) * 16 * 5,
        "Exact per-class row count",
    )

    check(
        metadata["dataset_sha256"] == data["hash"],
        "Experiment metadata dataset hash",
    )

    check(
        metadata["measurement_realizations"]
        == expected_realizations,
        "Metadata measurement realization count",
    )

    check(
        metadata["strategy_budget_trajectories"]
        == expected_trajectories,
        "Metadata trajectory count",
    )

    check(
        metadata["same_corrupted_measurements_across_strategies"]
        is True,
        "Shared corrupted readings across strategies",
    )

    check(
        metadata["same_corrupted_measurements_across_budgets"]
        is True,
        "Shared corrupted readings across budgets",
    )

    # -----------------------------------------------------
    # Verify trajectory uniqueness and keys.
    # -----------------------------------------------------

    keys = [
        "condition_type",
        "condition_level",
        "UDI",
        "repetition",
        "strategy",
        "resource_budget",
    ]

    check(
        not observed_results.duplicated(keys).any(),
        "No duplicate trajectory keys",
    )

    check(
        set(observed_results["strategy"]) == set(STRATEGIES),
        "All four strategies present",
    )

    check(
        set(observed_results["resource_budget"]) == set(BUDGETS),
        "All four resource budgets present",
    )

    check(
        set(observed_results["condition_level"]) == set(levels),
        "All approved corruption levels present",
    )

    # -----------------------------------------------------
    # Independently reconstruct every measurement and path.
    # -----------------------------------------------------

    print(
        "\nReconstructing measurement realizations and trajectories...",
        flush=True,
    )

    expected_rows = []

    rca_test = data["rca_test"]

    labels = data["labels"]

    total_realizations = expected_realizations

    completed_realizations = 0

    for level_index, level in enumerate(levels):

        print(
            f"\nCondition {level_index + 1}/{len(levels)}: {level}",
            flush=True,
        )

        for record_index, record in rca_test.iterrows():

            udi = int(record["UDI"])

            actual_fault = labels[record_index]

            for repetition in range(REPETITIONS):

                seed = realization_seed(
                    experiment_index,
                    level_index,
                    udi,
                    repetition,
                )

                if experiment_type == "gaussian_noise":

                    (
                        corrupted,
                        corruption_count,
                        clipping_count,
                    ) = reconstruct_gaussian(
                        record,
                        level,
                        data["configuration"],
                        seed,
                    )

                else:

                    (
                        corrupted,
                        corruption_count,
                        clipping_count,
                    ) = reconstruct_replacement(
                        record,
                        level,
                        data["normal_train"],
                        seed + 5_000_000_000,
                    )

                completed_realizations += 1

                # -----------------------------------------
                # Same reconstructed measurements across
                # all strategies and all budgets.
                # -----------------------------------------

                for budget in BUDGETS:

                    for strategy_index, strategy in enumerate(
                        STRATEGIES
                    ):

                        random_seed = selection_seed(
                            seed,
                            budget,
                            strategy_index,
                        )

                        replay = replay_diagnosis(
                            record=corrupted,
                            actual_fault=actual_fault,
                            strategy=strategy,
                            budget=budget,
                            random_seed=random_seed,
                            probability_data=data["probabilities"],
                            definitions=data["definitions"],
                            priors=data["priors"],
                            costs=data["costs"],
                            fixed_ranking=data["fixed_ranking"],
                        )

                        expected_rows.append({

                            "condition_type": experiment_type,

                            "condition_level": float(level),

                            "UDI": udi,

                            "repetition": repetition,

                            "actual_fault": actual_fault,

                            "strategy": strategy,

                            "resource_budget": budget,

                            "measurement_corruption_count": (
                                corruption_count
                            ),

                            "measurement_corruption_rate": (
                                corruption_count / 5
                            ),

                            "negative_value_clipping_count": (
                                clipping_count
                            ),

                            "realization_seed": seed,

                            **replay,
                        })

            if (
                completed_realizations % 500 == 0
                or completed_realizations == total_realizations
            ):

                print(
                    "Reconstructed realizations:",
                    f"{completed_realizations:,}/{total_realizations:,}",
                    "| trajectories:",
                    f"{len(expected_rows):,}",
                    flush=True,
                )

    expected = pd.DataFrame(expected_rows)

    check(
        len(expected) == expected_trajectories,
        "Independent replay produced exact trajectory count",
    )

    del expected_rows

    # -----------------------------------------------------
    # Compare every recorded trajectory.
    # -----------------------------------------------------

    print(
        "\nComparing all trajectory results...",
        flush=True,
    )

    observed = (
        observed_results
        .sort_values(keys)
        .reset_index(drop=True)
    )

    expected = (
        expected
        .sort_values(keys)
        .reset_index(drop=True)
    )

    check(
        observed[keys].equals(expected[keys]),
        "Trajectory identity and ordering keys match",
    )

    exact_columns = [

        "actual_fault",

        "predicted_fault",

        "top1_correct",

        "top3_correct",

        "completed_test_count",

        "completed_tests",

        "test_sequence",

        "resource_consumed",

        "remaining_budget",

        "measurement_corruption_count",

        "negative_value_clipping_count",

        "realization_seed",
    ]

    for column in exact_columns:

        check(
            observed[column].astype(str).equals(
                expected[column].astype(str)
            ),
            f"All trajectories independently match: {column}",
        )

    float_columns = [

        "measurement_corruption_rate",

        "budget_utilization",

        "posterior_entropy_bits",

        "entropy_reduction_bits",

        "maximum_posterior_probability",

        "posterior_TWF",

        "posterior_HDF",

        "posterior_PWF",

        "posterior_OSF",

        "posterior_RNF",
    ]

    for column in float_columns:

        check(
            np.allclose(
                observed[column].to_numpy(dtype=float),
                expected[column].to_numpy(dtype=float),
                atol=1e-10,
                rtol=1e-10,
            ),
            f"All trajectories independently match: {column}",
        )

    # -----------------------------------------------------
    # Recompute aggregate and per-class metrics.
    # -----------------------------------------------------

    print(
        "\nReconstructing aggregate metrics...",
        flush=True,
    )

    expected_summary = reconstruct_summary(expected)

    expected_class = reconstruct_per_class(expected)

    stored_summary = (
        stored_summary
        .sort_values([
            "condition_type",
            "condition_level",
            "resource_budget",
            "strategy",
        ])
        .reset_index(drop=True)
    )

    expected_summary = (
        expected_summary
        .sort_values([
            "condition_type",
            "condition_level",
            "resource_budget",
            "strategy",
        ])
        .reset_index(drop=True)
    )

    summary_keys = [

        "condition_type",

        "condition_level",

        "resource_budget",

        "strategy",

        "record_evaluations",
    ]

    check(
        stored_summary[summary_keys].astype(str).equals(
            expected_summary[summary_keys].astype(str)
        ),
        "Summary group identities and sample counts match",
    )

    summary_metrics = [

        "top1_accuracy",

        "top3_accuracy",

        "macro_f1",

        "mean_posterior_entropy_bits",

        "mean_entropy_reduction_bits",

        "mean_resource_consumed",

        "mean_budget_utilization",

        "mean_tests_completed",

        "mean_corruption_count",

        "mean_corruption_rate",

        "mean_clipping_count",
    ]

    for column in summary_metrics:

        check(
            np.allclose(
                stored_summary[column].to_numpy(dtype=float),
                expected_summary[column].to_numpy(dtype=float),
                atol=1e-10,
                rtol=1e-10,
            ),
            f"Aggregate metric independently reproduced: {column}",
        )

    # -----------------------------------------------------
    # Per-class metrics.
    # -----------------------------------------------------

    stored_class = (
        stored_class
        .sort_values([
            "condition_type",
            "condition_level",
            "resource_budget",
            "strategy",
            "fault",
        ])
        .reset_index(drop=True)
    )

    expected_class = (
        expected_class
        .sort_values([
            "condition_type",
            "condition_level",
            "resource_budget",
            "strategy",
            "fault",
        ])
        .reset_index(drop=True)
    )

    class_keys = [

        "condition_type",

        "condition_level",

        "resource_budget",

        "strategy",

        "fault",

        "support",
    ]

    check(
        stored_class[class_keys].astype(str).equals(
            expected_class[class_keys].astype(str)
        ),
        "Per-class group identities and support match",
    )

    for column in ["precision", "recall", "f1"]:

        check(
            np.allclose(
                stored_class[column].to_numpy(dtype=float),
                expected_class[column].to_numpy(dtype=float),
                atol=1e-10,
                rtol=1e-10,
            ),
            f"Per-class metric independently reproduced: {column}",
        )

    # -----------------------------------------------------
    # Structural checks.
    # -----------------------------------------------------

    check(
        (
            observed_results["resource_consumed"]
            <= observed_results["resource_budget"]
        ).all(),
        "No trajectory exceeds its resource budget",
    )

    check(
        (
            observed_results["resource_consumed"]
            + observed_results["remaining_budget"]
            == observed_results["resource_budget"]
        ).all(),
        "Resource accounting independently verified",
    )

    posterior_columns = [

        "posterior_TWF",

        "posterior_HDF",

        "posterior_PWF",

        "posterior_OSF",

        "posterior_RNF",
    ]

    check(
        np.allclose(
            observed_results[posterior_columns].sum(axis=1),
            1.0,
            atol=TOL,
        ),
        "All recorded posterior distributions normalize",
    )

    print(
        "\nEXPERIMENT VALIDATION PASSED:",
        experiment_type,
        flush=True,
    )

    return {

        "realizations": expected_realizations,

        "trajectories": expected_trajectories,

        "summary_groups": len(expected_summary),

        "per_class_rows": len(expected_class),
    }


# =========================================================
# MAIN
# =========================================================

def main():

    global _CHECK_COUNT

    print("=" * 76)

    print(
        "SPRINT 4.4 - INDEPENDENT SENSOR CORRUPTION VALIDATION"
    )

    print("=" * 76)

    data = load_inputs()

    gaussian = validate_experiment(
        data,
        "gaussian_noise",
        GAUSSIAN_LEVELS,
        0,
    )

    replacement = validate_experiment(
        data,
        "random_replacement",
        REPLACEMENT_LEVELS,
        1,
    )

    combined_realizations = (
        gaussian["realizations"]
        + replacement["realizations"]
    )

    combined_trajectories = (
        gaussian["trajectories"]
        + replacement["trajectories"]
    )

    check(
        combined_realizations == 65000,
        "Combined measurement realization count equals 65,000",
    )

    check(
        combined_trajectories == 1040000,
        "Combined trajectory count equals 1,040,000",
    )

    combined_summary = pd.read_csv(
        ROOT / "reports/sprint4/sensor_corruption_summary.csv"
    )

    combined_class = pd.read_csv(
        ROOT / "reports/sprint4/sensor_corruption_per_class.csv"
    )

    check(
        len(combined_summary) == 160,
        "Combined summary contains 160 groups",
    )

    check(
        len(combined_class) == 800,
        "Combined per-class output contains 800 rows",
    )

    print("\n" + "=" * 76)

    print(
        "ALL SPRINT 4.4 INDEPENDENT VALIDATION CHECKS PASSED"
    )

    print("=" * 76)

    print(
        "Gaussian measurement realizations:",
        gaussian["realizations"],
    )

    print(
        "Gaussian trajectories:",
        gaussian["trajectories"],
    )

    print(
        "Replacement measurement realizations:",
        replacement["realizations"],
    )

    print(
        "Replacement trajectories:",
        replacement["trajectories"],
    )

    print(
        "Combined measurement realizations:",
        combined_realizations,
    )

    print(
        "Combined trajectories:",
        combined_trajectories,
    )

    print(
        "Independent EIG cache entries:",
        len(_EIG_CACHE),
    )

    print(
        "Total validation assertions:",
        f"{_CHECK_COUNT:,}",
    )


if __name__ == "__main__":

    main()
