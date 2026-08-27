import pandas as pd

from backend.core.history.config import (
    PROCESSED_DATA_PATH,
)

from backend.core.rootcause.engine import (
    load_root_cause_engine,
)

from backend.core.recommendations.engine import (
    load_recommendation_engine,
)


FAILURE_COLUMNS = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def main():

    print("=" * 78)
    print(
        "ROOTCAUSE AI - "
        "RECOMMENDATION ENGINE TEST"
    )
    print("=" * 78)

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    failures = df[
        df[FAILURE_COLUMNS]
        .sum(axis=1)
        == 1
    ].head(5)

    rootcause_engine = (
        load_root_cause_engine()
    )

    recommendation_engine = (
        load_recommendation_engine()
    )

    for number, (_, row) in enumerate(
        failures.iterrows(),
        start=1,
    ):

        record = row.to_dict()

        investigation = (
            rootcause_engine
            .investigate(
                record
            )
        )

        result = (
            recommendation_engine
            .generate(
                investigation
            )
        )

        print(
            "\n"
            + "=" * 78
        )

        print(
            f"RECOMMENDATION TEST #{number}"
        )

        print(
            f"UDI: {int(row['UDI'])}"
        )

        print(
            f"Root Cause: "
            f"{result['root_cause']}"
        )

        print(
            f"Confidence: "
            f"{result['diagnostic_confidence_percent']}%"
        )

        print(
            f"Severity: "
            f"{result['severity'].upper()}"
        )

        print(
            "\nRecommended Actions"
        )

        print(
            "-------------------"
        )

        for index, item in enumerate(
            result["recommendations"],
            start=1,
        ):

            print(
                f"\n{index}. "
                f"[{item['priority'].upper()}] "
                f"{item['action']}"
            )

            print(
                f"   Reason: "
                f"{item['reason']}"
            )

            print(
                f"   Expected Impact: "
                f"{item['expected_impact']}"
            )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "RECOMMENDATION ENGINE TEST COMPLETED"
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":

    main()