
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "reports/sprint2/evaluation/per_step_metrics.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports/sprint2/evaluation"
    / "paired_bootstrap_confidence_intervals.csv"
)

BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

METRICS = [
    "top1_correct",
    "top3_correct",
    "posterior_entropy_bits",
    "entropy_reduction_bits",
]


def percentile_interval(values):
    alpha = 1.0 - CONFIDENCE_LEVEL

    lower = np.quantile(values, alpha / 2)
    upper = np.quantile(values, 1 - alpha / 2)

    return float(lower), float(upper)


def bootstrap_paired_difference(
    adaptive_values,
    comparison_values,
    rng,
):
    adaptive_values = np.asarray(
        adaptive_values,
        dtype=float,
    )

    comparison_values = np.asarray(
        comparison_values,
        dtype=float,
    )

    if len(adaptive_values) != len(comparison_values):
        raise ValueError(
            "Paired arrays must have equal lengths."
        )

    differences = adaptive_values - comparison_values

    observed_difference = float(
        differences.mean()
    )

    n_records = len(differences)

    bootstrap_means = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=float,
    )

    for iteration in range(BOOTSTRAP_ITERATIONS):

        sampled_indices = rng.integers(
            0,
            n_records,
            size=n_records,
        )

        bootstrap_means[iteration] = (
            differences[sampled_indices].mean()
        )

    ci_lower, ci_upper = percentile_interval(
        bootstrap_means
    )

    return {
        "mean_difference": observed_difference,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
    }


def main():

    print("=" * 72)
    print("SPRINT 2.6 - PAIRED BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 72)

    rng = np.random.default_rng(RANDOM_SEED)

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "UDI",
        "strategy",
        "replicate",
        "step",
        "top1_correct",
        "top3_correct",
        "posterior_entropy_bits",
        "entropy_reduction_bits",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    expected_strategies = {
        "adaptive",
        "fixed_order",
        "random",
    }

    if set(df["strategy"].unique()) != expected_strategies:
        raise ValueError(
            "Unexpected strategy names in evaluation CSV."
        )

    records = sorted(
        df["UDI"].unique().tolist()
    )

    if len(records) != 65:
        raise ValueError(
            f"Expected 65 held-out records, found {len(records)}."
        )

    print("\nHeld-out records:", len(records))
    print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)
    print("Confidence level:", CONFIDENCE_LEVEL)

    results = []

    for step in range(1, 6):

        step_df = df[df["step"] == step].copy()

        adaptive = (
            step_df[
                step_df["strategy"] == "adaptive"
            ]
            .set_index("UDI")
            .sort_index()
        )

        fixed = (
            step_df[
                step_df["strategy"] == "fixed_order"
            ]
            .set_index("UDI")
            .sort_index()
        )

        random_per_record = (
            step_df[
                step_df["strategy"] == "random"
            ]
            .groupby("UDI")[METRICS]
            .mean()
            .sort_index()
        )

        if not adaptive.index.is_unique:
            raise ValueError(
                f"Duplicate adaptive records at step {step}."
            )

        if not fixed.index.is_unique:
            raise ValueError(
                f"Duplicate fixed-order records at step {step}."
            )

        if (
            len(adaptive) != 65
            or len(fixed) != 65
            or len(random_per_record) != 65
        ):
            raise ValueError(
                f"Incomplete record coverage at step {step}."
            )

        if not (
            adaptive.index.equals(fixed.index)
            and adaptive.index.equals(random_per_record.index)
        ):
            raise ValueError(
                f"Record pairing mismatch at step {step}."
            )

        comparisons = {
            "adaptive_vs_random": random_per_record,
            "adaptive_vs_fixed": fixed,
        }

        for comparison_name, comparison_df in comparisons.items():

            for metric in METRICS:

                analysis = bootstrap_paired_difference(
                    adaptive[metric].to_numpy(),
                    comparison_df[metric].to_numpy(),
                    rng,
                )

                results.append({
                    "step": step,
                    "comparison": comparison_name,
                    "metric": metric,
                    **analysis,
                })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 72)
    print("TOP-1 ACCURACY: ADAPTIVE VS RANDOM")
    print("=" * 72)

    selected = results_df[
        (
            results_df["comparison"]
            == "adaptive_vs_random"
        )
        &
        (
            results_df["metric"]
            == "top1_correct"
        )
    ]

    print(
        selected[
            [
                "step",
                "mean_difference",
                "ci_lower",
                "ci_upper",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 72)
    print("TOP-1 ACCURACY: ADAPTIVE VS FIXED ORDER")
    print("=" * 72)

    selected = results_df[
        (
            results_df["comparison"]
            == "adaptive_vs_fixed"
        )
        &
        (
            results_df["metric"]
            == "top1_correct"
        )
    ]

    print(
        selected[
            [
                "step",
                "mean_difference",
                "ci_lower",
                "ci_upper",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 72)
    print("POSTERIOR ENTROPY: ADAPTIVE VS RANDOM")
    print("=" * 72)

    selected = results_df[
        (
            results_df["comparison"]
            == "adaptive_vs_random"
        )
        &
        (
            results_df["metric"]
            == "posterior_entropy_bits"
        )
    ]

    print(
        selected[
            [
                "step",
                "mean_difference",
                "ci_lower",
                "ci_upper",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 72)
    print("POSTERIOR ENTROPY: ADAPTIVE VS FIXED ORDER")
    print("=" * 72)

    selected = results_df[
        (
            results_df["comparison"]
            == "adaptive_vs_fixed"
        )
        &
        (
            results_df["metric"]
            == "posterior_entropy_bits"
        )
    ]

    print(
        selected[
            [
                "step",
                "mean_difference",
                "ci_lower",
                "ci_upper",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nRESULT FILE:")
    print(OUTPUT_PATH)

    print("\nPAIRED BOOTSTRAP ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
