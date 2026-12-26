from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SPRINT 5.3 - STATISTICAL ROBUSTNESS ANALYSIS
# ============================================================

BOOTSTRAP_ITERATIONS = 10_000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 20261223

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPRINT2_STEP_FILE = (
    PROJECT_ROOT / "reports/sprint2/evaluation/per_step_metrics.csv"
)
SPRINT2_RECORD_FILE = (
    PROJECT_ROOT / "reports/sprint2/evaluation/per_record_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports/sprint5/statistical_analysis"

EXPECTED_FAULT_COUNTS = {
    "HDF": 21,
    "OSF": 16,
    "PWF": 16,
    "RNF": 4,
    "TWF": 8,
}

METRICS = {
    "top1_accuracy": "top1_correct",
    "top3_accuracy": "top3_correct",
    "posterior_entropy_bits": "posterior_entropy_bits",
    "entropy_reduction_bits": "entropy_reduction_bits",
    "maximum_posterior_probability": "maximum_posterior_probability",
}

STRATEGY_PAIRS = [
    ("adaptive", "fixed_order"),
    ("adaptive", "random"),
    ("fixed_order", "random"),
]


def validate_fault_distribution(mapping):
    counts = mapping["actual_fault"].value_counts().to_dict()

    if counts != EXPECTED_FAULT_COUNTS:
        raise ValueError(
            f"Fault distribution mismatch: {counts}"
        )

    if mapping["UDI"].nunique() != 65:
        raise ValueError("Expected exactly 65 unique UDIs.")

    if mapping["UDI"].duplicated().any():
        raise ValueError("Duplicate UDI-fault mappings detected.")

    print("PASS: 65 UDI-fault mappings verified.")
    print("PASS: All five fault-class counts verified.")


def generate_bootstrap_indices(mapping):
    """Generate stratified UDI-cluster bootstrap selections."""

    udi_order = sorted(mapping["UDI"].tolist())
    position = {udi: i for i, udi in enumerate(udi_order)}

    rng = np.random.default_rng(RANDOM_SEED)
    strata = []

    for fault in sorted(EXPECTED_FAULT_COUNTS):
        fault_udis = mapping.loc[
            mapping["actual_fault"] == fault, "UDI"
        ].tolist()

        positions = np.array(
            [position[udi] for udi in fault_udis],
            dtype=int,
        )

        sampled = rng.choice(
            positions,
            size=len(positions),
            replace=True,
        )

        # Generate each iteration separately below.
        strata.append(positions)

    indices = np.empty(
        (BOOTSTRAP_ITERATIONS, len(udi_order)),
        dtype=int,
    )

    for iteration in range(BOOTSTRAP_ITERATIONS):
        selected = []

        for positions in strata:
            selected.extend(
                rng.choice(
                    positions,
                    size=len(positions),
                    replace=True,
                ).tolist()
            )

        indices[iteration] = selected

    return udi_order, indices


def summarize_values(values, bootstrap_indices):
    """Mean and percentile confidence interval across UDIs."""

    values = np.asarray(values, dtype=float)

    if len(values) != bootstrap_indices.shape[1]:
        raise ValueError("Bootstrap vector length mismatch.")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite values found in metric vector.")

    bootstrap_estimates = values[bootstrap_indices].mean(axis=1)

    alpha = 1.0 - CONFIDENCE_LEVEL

    return {
        "estimate": float(values.mean()),
        "ci_lower": float(
            np.quantile(bootstrap_estimates, alpha / 2)
        ),
        "ci_upper": float(
            np.quantile(bootstrap_estimates, 1 - alpha / 2)
        ),
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
    }


def load_sprint2_data():
    print("\n[1] LOADING SPRINT 2 SOURCE DATA")

    steps = pd.read_csv(SPRINT2_STEP_FILE)

    records = pd.read_csv(
        SPRINT2_RECORD_FILE,
        usecols=["UDI", "actual_fault"],
    )

    mapping = records.drop_duplicates()

    validate_fault_distribution(mapping)

    expected_columns = {
        "UDI", "strategy", "replicate", "step",
        *METRICS.values(),
    }

    missing = expected_columns - set(steps.columns)

    if missing:
        raise ValueError(
            f"Missing per-step columns: {sorted(missing)}"
        )

    if steps["UDI"].nunique() != 65:
        raise ValueError("Unexpected Sprint 2 UDI count.")

    if steps.duplicated(
        ["UDI", "strategy", "replicate", "step"]
    ).any():
        raise ValueError("Duplicate UDI-strategy-replicate-step keys.")

    steps = steps.merge(
        mapping,
        on="UDI",
        how="left",
        validate="many_to_one",
    )

    if steps["actual_fault"].isna().any():
        raise ValueError("Missing fault labels after UDI mapping.")

    expected_strategies = {
        "adaptive", "fixed_order", "random"
    }

    if set(steps["strategy"].unique()) != expected_strategies:
        raise ValueError("Unexpected Sprint 2 strategy set.")

    if sorted(steps["step"].unique().tolist()) != [1, 2, 3, 4, 5]:
        raise ValueError("Unexpected diagnostic step values.")

    print("Rows:", len(steps))
    print("Unique UDIs:", steps["UDI"].nunique())
    print("Strategies:", sorted(steps["strategy"].unique()))
    print("Diagnostic budgets:", sorted(steps["step"].unique()))

    return steps, mapping


def build_udi_metric_table(steps, udi_order):
    """Average repeated trajectories within each UDI."""

    print("\n[2] BUILDING UDI-LEVEL METRICS")

    grouped = (
        steps.groupby(
            ["UDI", "strategy", "step"],
            as_index=False,
        )
        .agg({
            source: "mean"
            for source in METRICS.values()
        })
    )

    expected_repetitions = {
        "adaptive": 1,
        "fixed_order": 1,
        "random": 100,
    }

    repetitions = (
        steps.groupby(["UDI", "strategy", "step"])
        ["replicate"]
        .nunique()
    )

    for strategy, expected in expected_repetitions.items():
        observed = repetitions.xs(
            strategy,
            level="strategy",
        )

        if not (observed == expected).all():
            raise ValueError(
                f"Unexpected repetition count for {strategy}."
            )

    print("PASS: Adaptive and fixed-order have one trajectory per UDI.")
    print("PASS: Random has 100 trajectories per UDI.")
    print("PASS: Random repetitions will be averaged within UDI.")

    return grouped, udi_order


def run_sprint2_analysis():
    print("\n" + "=" * 76)
    print("SPRINT 5.3 - SPRINT 2 CLUSTER BOOTSTRAP ANALYSIS")
    print("=" * 76)

    steps, mapping = load_sprint2_data()

    udi_order, bootstrap_indices = generate_bootstrap_indices(
        mapping
    )

    grouped, _ = build_udi_metric_table(steps, udi_order)

    indexed = grouped.set_index(
        ["UDI", "strategy", "step"]
    )

    estimate_rows = []
    comparison_rows = []

    print("\n[3] CALCULATING STRATEGY ESTIMATES")

    for step in range(1, 6):
        for strategy in ["adaptive", "fixed_order", "random"]:
            subset = indexed.xs(
                (strategy, step),
                level=("strategy", "step"),
            ).reindex(udi_order)

            if subset.isna().any().any():
                raise ValueError(
                    f"Missing UDI metric for {strategy}, step {step}."
                )

            for metric_name, source_column in METRICS.items():
                result = summarize_values(
                    subset[source_column].to_numpy(),
                    bootstrap_indices,
                )

                estimate_rows.append({
                    "sprint": 2,
                    "experiment": "information_gain_selection",
                    "step": step,
                    "budget_type": "number_of_tests",
                    "strategy": strategy,
                    "metric": metric_name,
                    **result,
                    "independent_units": 65,
                })

        print(f"  Completed diagnostic budget: {step}")

    print("\n[4] CALCULATING PAIRED STRATEGY DIFFERENCES")

    for step in range(1, 6):
        for first, second in STRATEGY_PAIRS:
            first_data = indexed.xs(
                (first, step),
                level=("strategy", "step"),
            ).reindex(udi_order)

            second_data = indexed.xs(
                (second, step),
                level=("strategy", "step"),
            ).reindex(udi_order)

            for metric_name, source_column in METRICS.items():
                differences = (
                    first_data[source_column].to_numpy()
                    - second_data[source_column].to_numpy()
                )

                result = summarize_values(
                    differences,
                    bootstrap_indices,
                )

                comparison_rows.append({
                    "sprint": 2,
                    "experiment": "information_gain_selection",
                    "step": step,
                    "budget_type": "number_of_tests",
                    "strategy_a": first,
                    "strategy_b": second,
                    "difference_definition": "strategy_a_minus_strategy_b",
                    "metric": metric_name,
                    **result,
                    "independent_units": 65,
                })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    estimates = pd.DataFrame(estimate_rows)
    comparisons = pd.DataFrame(comparison_rows)

    estimates_path = OUTPUT_DIR / "sprint2_bootstrap_estimates.csv"
    comparisons_path = OUTPUT_DIR / "sprint2_paired_comparisons.csv"

    estimates.to_csv(estimates_path, index=False)
    comparisons.to_csv(comparisons_path, index=False)

    # Read back and validate persisted outputs.
    check_estimates = pd.read_csv(estimates_path)
    check_comparisons = pd.read_csv(comparisons_path)

    if len(check_estimates) != 75:
        raise ValueError("Unexpected Sprint 2 estimate row count.")

    if len(check_comparisons) != 75:
        raise ValueError("Unexpected Sprint 2 comparison row count.")

    if check_estimates.isna().any().any():
        raise ValueError("Null values in Sprint 2 estimates.")

    if check_comparisons.isna().any().any():
        raise ValueError("Null values in Sprint 2 comparisons.")

    print("\n[5] OUTPUT VALIDATION")
    print("PASS: Estimate rows:", len(check_estimates))
    print("PASS: Paired comparison rows:", len(check_comparisons))
    print("PASS: All confidence intervals contain finite values.")
    print("PASS: Output readback verified.")

    print("\nGenerated files:")
    print(estimates_path)
    print(comparisons_path)

    print("\n" + "=" * 76)
    print("SPRINT 2 STATISTICAL ANALYSIS COMPLETE")
    print("=" * 76)


def main():
    print("=" * 76)
    print("SPRINT 5.3 - STATISTICAL ROBUSTNESS ANALYSIS")
    print("=" * 76)

    print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)
    print("Confidence level:", CONFIDENCE_LEVEL)
    print("Random seed:", RANDOM_SEED)
    print("Independent sampling unit: UDI")
    print("Resampling: stratified cluster bootstrap")

    run_sprint2_analysis()
    run_sprint4_analysis()



from pathlib import Path

# ============================================================
# SPRINT 4 - RESOURCE AND RELIABILITY ANALYSIS
# ============================================================

SPRINT4_FILES = {
    "missing_telemetry": (
        PROJECT_ROOT
        / "reports/sprint4/missing_telemetry/"
        / "missing_telemetry_record_results.csv.gz",
        "missingness_rate",
    ),
    "gaussian_noise": (
        PROJECT_ROOT
        / "reports/sprint4/sensor_noise/"
        / "sensor_noise_record_results.csv.gz",
        "condition_level",
    ),
    "random_replacement": (
        PROJECT_ROOT
        / "reports/sprint4/unreliable_telemetry/"
        / "replacement_contamination_record_results.csv.gz",
        "condition_level",
    ),
}

SPRINT4_METRICS = {
    "top1_accuracy": "top1_correct",
    "top3_accuracy": "top3_correct",
    "posterior_entropy_bits": "posterior_entropy_bits",
    "entropy_reduction_bits": "entropy_reduction_bits",
    "resource_consumed": "resource_consumed",
    "budget_utilization": "budget_utilization",
    "tests_completed": "completed_test_count",
}

SPRINT4_STRATEGIES = [
    "adaptive_cost_aware",
    "adaptive_eig_only",
    "fixed_cost_aware",
    "random_feasible",
]

SPRINT4_BUDGETS = [2, 3, 5, 7]


def load_sprint4_experiment(name, path, condition_column):
    """Load one experiment and construct UDI-level means."""

    print(f"\nLoading {name}...")

    columns = [
        "UDI",
        "repetition",
        "strategy",
        "resource_budget",
        condition_column,
        *SPRINT4_METRICS.values(),
    ]

    data = pd.read_csv(path, usecols=columns)

    if data.isna().any().any():
        raise ValueError(f"{name}: missing values detected.")

    if data["UDI"].nunique() != 65:
        raise ValueError(f"{name}: expected 65 UDIs.")

    if set(data["strategy"].unique()) != set(SPRINT4_STRATEGIES):
        raise ValueError(f"{name}: unexpected strategy set.")

    if sorted(data["resource_budget"].unique()) != SPRINT4_BUDGETS:
        raise ValueError(f"{name}: unexpected budget values.")

    if data.duplicated([
        "UDI", condition_column, "strategy",
        "resource_budget", "repetition"
    ]).any():
        raise ValueError(f"{name}: duplicate trajectory keys.")

    counts = data.groupby([
        "UDI", condition_column, "strategy", "resource_budget"
    ]).size()

    if not counts.eq(100).all():
        raise ValueError(f"{name}: expected 100 repetitions per cell.")

    grouped = (
        data.groupby([
            "UDI", condition_column, "strategy", "resource_budget"
        ], as_index=False)
        .agg({
            column: "mean"
            for column in SPRINT4_METRICS.values()
        })
    )

    if len(grouped) != (
        65 * data[condition_column].nunique()
        * len(SPRINT4_STRATEGIES) * len(SPRINT4_BUDGETS)
    ):
        raise ValueError(f"{name}: unexpected grouped row count.")

    print("  Raw rows:", len(data))
    print("  UDI count:", data["UDI"].nunique())
    print("  Condition levels:", sorted(data[condition_column].unique()))
    print("  UDI-level cells:", len(grouped))
    print("  PASS: 100 repetitions averaged within each cell.")

    return grouped, sorted(data[condition_column].unique())


def analyze_sprint4_experiment(
    name, grouped, condition_column, conditions, udi_order, bootstrap_indices
):
    estimates = []
    comparisons = []
    degradation = []

    indexed = grouped.set_index([
        "UDI", condition_column, "strategy", "resource_budget"
    ])

    for condition in conditions:
        for budget in SPRINT4_BUDGETS:
            for strategy in SPRINT4_STRATEGIES:
                subset = indexed.xs(
                    (condition, strategy, budget),
                    level=(condition_column, "strategy", "resource_budget")
                ).reindex(udi_order)

                if subset.isna().any().any():
                    raise ValueError(
                        f"{name}: missing cell for {condition}, {strategy}, {budget}"
                    )

                for metric, column in SPRINT4_METRICS.items():
                    result = summarize_values(
                        subset[column].to_numpy(),
                        bootstrap_indices,
                    )

                    estimates.append({
                        "sprint": 4,
                        "experiment": name,
                        "condition_type": name,
                        "condition_level": condition,
                        "resource_budget": budget,
                        "strategy": strategy,
                        "metric": metric,
                        **result,
                        "independent_units": 65,
                    })

            for first_index, first in enumerate(SPRINT4_STRATEGIES):
                for second in SPRINT4_STRATEGIES[first_index + 1:]:
                    first_data = indexed.xs(
                        (condition, first, budget),
                        level=(condition_column, "strategy", "resource_budget")
                    ).reindex(udi_order)

                    second_data = indexed.xs(
                        (condition, second, budget),
                        level=(condition_column, "strategy", "resource_budget")
                    ).reindex(udi_order)

                    for metric, column in SPRINT4_METRICS.items():
                        difference = (
                            first_data[column].to_numpy()
                            - second_data[column].to_numpy()
                        )

                        result = summarize_values(
                            difference, bootstrap_indices
                        )

                        comparisons.append({
                            "sprint": 4,
                            "experiment": name,
                            "condition_level": condition,
                            "resource_budget": budget,
                            "strategy_a": first,
                            "strategy_b": second,
                            "difference_definition": "strategy_a_minus_strategy_b",
                            "metric": metric,
                            **result,
                            "independent_units": 65,
                        })

    # Compare each nonzero corruption condition with zero corruption.
    if 0.0 not in conditions:
        raise ValueError(f"{name}: zero-condition reference is missing.")

    for condition in conditions:
        if condition == 0.0:
            continue

        for budget in SPRINT4_BUDGETS:
            for strategy in SPRINT4_STRATEGIES:
                current = indexed.xs(
                    (condition, strategy, budget),
                    level=(condition_column, "strategy", "resource_budget")
                ).reindex(udi_order)

                reference = indexed.xs(
                    (0.0, strategy, budget),
                    level=(condition_column, "strategy", "resource_budget")
                ).reindex(udi_order)

                for metric, column in SPRINT4_METRICS.items():
                    difference = (
                        current[column].to_numpy()
                        - reference[column].to_numpy()
                    )

                    result = summarize_values(
                        difference, bootstrap_indices
                    )

                    degradation.append({
                        "sprint": 4,
                        "experiment": name,
                        "condition_level": condition,
                        "reference_condition_level": 0.0,
                        "resource_budget": budget,
                        "strategy": strategy,
                        "difference_definition": "condition_minus_zero_condition",
                        "metric": metric,
                        **result,
                        "independent_units": 65,
                    })

    return estimates, comparisons, degradation


def run_sprint4_analysis():
    print("\n" + "=" * 76)
    print("SPRINT 5.3 - SPRINT 4 CLUSTER BOOTSTRAP ANALYSIS")
    print("=" * 76)

    mapping = pd.read_csv(
        SPRINT2_RECORD_FILE,
        usecols=["UDI", "actual_fault"],
    ).drop_duplicates()

    validate_fault_distribution(mapping)

    udi_order, bootstrap_indices = generate_bootstrap_indices(mapping)

    all_estimates = []
    all_comparisons = []
    all_degradation = []

    for name, (path, condition_column) in SPRINT4_FILES.items():
        grouped, conditions = load_sprint4_experiment(
            name, path, condition_column
        )

        estimates, comparisons, degradation = analyze_sprint4_experiment(
            name,
            grouped,
            condition_column,
            conditions,
            udi_order,
            bootstrap_indices,
        )

        all_estimates.extend(estimates)
        all_comparisons.extend(comparisons)
        all_degradation.extend(degradation)

        print(f"PASS: {name} statistical analysis completed.")

    estimate_df = pd.DataFrame(all_estimates)
    comparison_df = pd.DataFrame(all_comparisons)
    degradation_df = pd.DataFrame(all_degradation)

    estimate_path = OUTPUT_DIR / "sprint4_bootstrap_estimates.csv"
    comparison_path = OUTPUT_DIR / "sprint4_paired_comparisons.csv"
    degradation_path = OUTPUT_DIR / "sprint4_condition_degradation.csv"

    estimate_df.to_csv(estimate_path, index=False)
    comparison_df.to_csv(comparison_path, index=False)
    degradation_df.to_csv(degradation_path, index=False)

    # Read-back validation.
    estimate_check = pd.read_csv(estimate_path)
    comparison_check = pd.read_csv(comparison_path)
    degradation_check = pd.read_csv(degradation_path)

    expected_estimates = (
        (6 * 4 * 4) + (5 * 4 * 4) + (5 * 4 * 4)
    ) * len(SPRINT4_METRICS)

    expected_comparisons = (
        (6 * 4 * 6) + (5 * 4 * 6) + (5 * 4 * 6)
    ) * len(SPRINT4_METRICS)

    expected_degradation = (
        (5 * 4 * 4) + (4 * 4 * 4) + (4 * 4 * 4)
    ) * len(SPRINT4_METRICS)

    if len(estimate_check) != expected_estimates:
        raise ValueError("Sprint 4 estimate row count mismatch.")

    if len(comparison_check) != expected_comparisons:
        raise ValueError("Sprint 4 comparison row count mismatch.")

    if len(degradation_check) != expected_degradation:
        raise ValueError("Sprint 4 degradation row count mismatch.")

    for frame in [
        estimate_check, comparison_check, degradation_check
    ]:
        if not np.isfinite(
            frame[["estimate", "ci_lower", "ci_upper"]].to_numpy()
        ).all():
            raise ValueError("Non-finite Sprint 4 statistical result.")

        if not (frame["ci_lower"] <= frame["estimate"]).all():
            raise ValueError("Invalid lower confidence interval.")

        if not (frame["estimate"] <= frame["ci_upper"]).all():
            raise ValueError("Invalid upper confidence interval.")

    print("\n[SPRINT 4 OUTPUT VALIDATION]")
    print("Estimate rows:", len(estimate_check))
    print("Paired strategy comparison rows:", len(comparison_check))
    print("Condition degradation rows:", len(degradation_check))
    print("PASS: All output files read back successfully.")

    print("\nGenerated:")
    print(estimate_path)
    print(comparison_path)
    print(degradation_path)

    print("\n" + "=" * 76)
    print("SPRINT 4 STATISTICAL ANALYSIS COMPLETE")
    print("=" * 76)

if __name__ == "__main__":
    main()
