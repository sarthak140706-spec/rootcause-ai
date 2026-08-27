import pandas as pd

from backend.agents.orchestrator import (
    load_orchestrator,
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


def main():

    print("=" * 78)

    print(
        "ROOTCAUSE AI - "
        "AGENTIC INVESTIGATION TEST"
    )

    print("=" * 78)

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    mask = (
        df[FAILURE_COLUMNS]
        .sum(axis=1)
        == 1
    )

    failures = (
        df[mask]
        .head(3)
    )

    orchestrator = (
        load_orchestrator()
    )

    for number, (
        _,
        row,
    ) in enumerate(
        failures.iterrows(),
        start=1,
    ):

        print(
            "\n"
            + "=" * 78
        )

        print(
            f"INVESTIGATION TEST #{number}"
        )

        print(
            f"UDI: {int(row['UDI'])}"
        )

        result = (
            orchestrator
            .investigate(
                row.to_dict()
            )
        )

        print(
            f"\nIncident ID: "
            f"{result['incident_id']}"
        )

        print(
            f"Status: "
            f"{result['status']}"
        )

        print(
            "\nAgent Workflow"
        )

        print(
            "--------------"
        )

        for agent in (
            result[
                "agents"
            ]
        ):

            print(
                f"\n{agent['name']}"
            )

            print(
                f"  Question : "
                f"{agent['question']}"
            )

            print(
                f"  Status   : "
                f"{agent['status']}"
            )

            print(
                f"  Result   : "
                f"{agent['result']}"
            )

        if (
            result[
                "status"
            ]
            == "completed"
        ):

            root = result[
                "root_cause"
            ]

            print(
                "\nFinal Diagnosis"
            )

            print(
                "---------------"
            )

            print(
                f"{root['name']}"
            )

            print(
                f"Confidence: "
                f"{root['confidence_percent']}%"
            )

            print(
                f"Diagnostic status: "
                f"{result['diagnostic_status']}"
            )

            print(
                f"\nXAI features returned: "
                f"{len(result['xai'])}"
            )

            print(
                f"Evidence items returned: "
                f"{len(result['evidence'])}"
            )

            print(
                "\nRecommendation Preview:"
            )

            print(
                result[
                    "recommendation_preview"
                ].get(
                    "preview_recommendation"
                )
            )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "AGENTIC INVESTIGATION TEST COMPLETED"
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":

    main()