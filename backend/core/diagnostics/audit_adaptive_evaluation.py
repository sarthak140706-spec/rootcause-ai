
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

STEP_PATH = (
    PROJECT_ROOT
    / "reports/sprint2/evaluation/per_step_metrics.csv"
)

RECORD_PATH = (
    PROJECT_ROOT
    / "reports/sprint2/evaluation/per_record_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports/sprint2/evaluation"
)

METRICS = [
    "top1_correct",
    "top3_correct",
    "posterior_entropy_bits",
    "entropy_reduction_bits",
]


def main():

    print("=" * 68)
    print("SPRINT 2.6 - BUDGET-WISE STATISTICAL AUDIT")
    print("=" * 68)

    step_df = pd.read_csv(STEP_PATH)
    record_df = pd.read_csv(RECORD_PATH)

    adaptive = step_df[
        step_df["strategy"] == "adaptive"
    ]

    fixed = step_df[
        step_df["strategy"] == "fixed_order"
    ]

    random_df = step_df[
        step_df["strategy"] == "random"
    ]

    # -----------------------------------------------------
    # 1. Verify experimental structure
    # -----------------------------------------------------

    print("\n[1/4] Verifying experimental structure")

    assert len(adaptive) == 65 * 5
    assert len(fixed) == 65 * 5
    assert len(random_df) == 65 * 100 * 5

    print("Adaptive step records:", len(adaptive))
    print("Fixed-order step records:", len(fixed))
    print("Random step records:", len(random_df))

    # -----------------------------------------------------
    # 2. Random variability at every test budget
    # -----------------------------------------------------

    print("\n[2/4] Random strategy variability by budget")

    random_summary = []

    for step in range(1, 6):

        budget_df = random_df[
            random_df["step"] == step
        ]

        for metric in METRICS:

            per_record = (
                budget_df.groupby("UDI")[metric]
                .agg(["mean", "std"])
            )

            random_summary.append({
                "step": step,
                "metric": metric,
                "mean_across_records": float(
                    per_record["mean"].mean()
                ),
                "std_across_record_means": float(
                    per_record["mean"].std(ddof=0)
                ),
                "mean_within_record_std": float(
                    per_record["std"].fillna(0).mean()
                ),
            })

    random_summary_df = pd.DataFrame(random_summary)

    for metric in [
        "top1_correct",
        "top3_correct",
        "posterior_entropy_bits",
    ]:

        print(f"\n{metric}")

        selected = random_summary_df[
            random_summary_df["metric"] == metric
        ]

        print(
            selected[
                [
                    "step",
                    "mean_across_records",
                    "std_across_record_means",
                    "mean_within_record_std",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    # -----------------------------------------------------
    # 3. Paired adaptive versus random comparison
    # -----------------------------------------------------

    print("\n[3/4] Adaptive versus random paired comparison")

    paired_results = []

    for step in range(1, 6):

        adaptive_step = adaptive[
            adaptive["step"] == step
        ].set_index("UDI")

        random_step = random_df[
            random_df["step"] == step
        ]

        random_per_record = (
            random_step.groupby("UDI")[METRICS]
            .mean()
        )

        for metric in METRICS:

            differences = (
                adaptive_step[metric]
                - random_per_record[metric]
            )

            if metric == "posterior_entropy_bits":
                # Lower entropy is better.
                better = int((differences < -1e-12).sum())
                worse = int((differences > 1e-12).sum())
            else:
                # Higher accuracy or entropy reduction is better.
                better = int((differences > 1e-12).sum())
                worse = int((differences < -1e-12).sum())

            equal = 65 - better - worse

            paired_results.append({
                "step": step,
                "metric": metric,
                "adaptive_mean": float(
                    adaptive_step[metric].mean()
                ),
                "random_mean": float(
                    random_per_record[metric].mean()
                ),
                "mean_paired_difference": float(
                    differences.mean()
                ),
                "adaptive_better_records": better,
                "equal_records": equal,
                "adaptive_worse_records": worse,
            })

    paired_df = pd.DataFrame(paired_results)

    print("\nTOP-1 ACCURACY")

    print(
        paired_df[
            paired_df["metric"] == "top1_correct"
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nPOSTERIOR ENTROPY")

    print(
        paired_df[
            paired_df["metric"] == "posterior_entropy_bits"
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # -----------------------------------------------------
    # 4. Adaptive versus fixed-order
    # -----------------------------------------------------

    print("\n[4/4] Adaptive versus fixed-order comparison")

    fixed_comparison = []

    for step in range(1, 6):

        adaptive_step = adaptive[
            adaptive["step"] == step
        ].set_index("UDI")

        fixed_step = fixed[
            fixed["step"] == step
        ].set_index("UDI")

        for metric in METRICS:

            difference = (
                adaptive_step[metric]
                - fixed_step[metric]
            )

            fixed_comparison.append({
                "step": step,
                "metric": metric,
                "adaptive_mean": float(
                    adaptive_step[metric].mean()
                ),
                "fixed_mean": float(
                    fixed_step[metric].mean()
                ),
                "mean_difference": float(
                    difference.mean()
                ),
                "different_records": int(
                    (
                        difference.abs() > 1e-12
                    ).sum()
                ),
            })

    fixed_df = pd.DataFrame(fixed_comparison)

    print(
        fixed_df[
            fixed_df["metric"].isin([
                "top1_correct",
                "posterior_entropy_bits",
            ])
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Save audit outputs
    # -----------------------------------------------------

    random_summary_df.to_csv(
        OUTPUT_DIR / "random_budget_variability.csv",
        index=False
    )

    paired_df.to_csv(
        OUTPUT_DIR / "adaptive_random_paired_comparison.csv",
        index=False
    )

    fixed_df.to_csv(
        OUTPUT_DIR / "adaptive_fixed_comparison.csv",
        index=False
    )

    print("\nAUDIT FILES SAVED:")
    print("random_budget_variability.csv")
    print("adaptive_random_paired_comparison.csv")
    print("adaptive_fixed_comparison.csv")

    print("\nBUDGET-WISE AUDIT COMPLETED.")


if __name__ == "__main__":
    main()
