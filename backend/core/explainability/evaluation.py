import pandas as pd

from backend.core.explainability.engine import (
    load_explainability_engine,
)

from backend.core.history.config import (
    PROCESSED_DATA_PATH,
)


FAILURE_COLUMNS = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def actual_failure(row):

    active = [
        code
        for code in FAILURE_COLUMNS
        if int(row[code]) == 1
    ]

    if len(active) == 1:
        return active[0]

    return None


def main():

    print("=" * 75)

    print(
        "ROOTCAUSE AI - "
        "EXPLAINABLE AI ENGINE TEST"
    )

    print("=" * 75)

    # ---------------------------------------------------------
    # Load dataset
    # ---------------------------------------------------------

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    # Only single-failure cases

    mask = (
        df[FAILURE_COLUMNS]
        .sum(axis=1)
        == 1
    )

    failures = (
        df[mask]
        .copy()
        .head(5)
    )

    print(
        f"\nTesting "
        f"{len(failures)} "
        f"failure incidents..."
    )

    # ---------------------------------------------------------
    # Load engine
    # ---------------------------------------------------------

    engine = (
        load_explainability_engine()
    )

    # ---------------------------------------------------------
    # Evaluate samples
    # ---------------------------------------------------------

    for test_number, (
        _,
        row,
    ) in enumerate(
        failures.iterrows(),
        start=1,
    ):

        record = (
            row.to_dict()
        )

        result = (
            engine.explain(
                record
            )
        )

        actual = (
            actual_failure(
                row
            )
        )

        root = (
            result[
                "root_cause"
            ]
        )

        print(
            "\n"
            + "=" * 75
        )

        print(
            f"XAI TEST #{test_number}"
        )

        print(
            f"UDI: "
            f"{int(row['UDI'])}"
        )

        print(
            f"Actual failure: "
            f"{actual}"
        )

        print(
            f"Predicted: "
            f"{root['code']} - "
            f"{root['name']}"
        )

        print(
            f"Confidence: "
            f"{root['confidence_percent']:.2f}%"
        )

        print(
            f"Diagnostic status: "
            f"{result['diagnostic_status']}"
        )

        # -----------------------------------------------------
        # Summary
        # -----------------------------------------------------

        print(
            "\nExplanation Summary"
        )

        print(
            "-------------------"
        )

        print(
            result[
                "summary"
            ]
        )

        # -----------------------------------------------------
        # Feature contributions
        # -----------------------------------------------------

        print(
            "\nTop Feature Contributions"
        )

        print(
            "-------------------------"
        )

        for item in (
            result[
                "top_features"
            ]
        ):

            print(
                f"\n{item['feature']}"
            )

            print(
                f"  Importance : "
                f"{item['importance_percent']:.2f}%"
            )

            print(
                f"  Direction  : "
                f"{item['direction']}"
            )

            print(
                f"  Value      : "
                f"{item['value']}"
            )

            print(
                f"  Baseline   : "
                f"{item['baseline']}"
            )

            print(
                f"  Deviation  : "
                f"{item['deviation']}"
            )

            print(
                f"  Why        : "
                f"{item['description']}"
            )

        # -----------------------------------------------------
        # Supporting evidence
        # -----------------------------------------------------

        print(
            "\nSupporting Evidence"
        )

        print(
            "-------------------"
        )

        evidence = (
            result[
                "supporting_evidence"
            ]
        )

        if not evidence:

            print(
                "No additional evidence."
            )

        else:

            for item in evidence[:5]:

                print(
                    f"- "
                    f"{item['description']}"
                )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "XAI ENGINE TEST COMPLETED"
    )

    print(
        "=" * 75
    )


if __name__ == "__main__":

    main()