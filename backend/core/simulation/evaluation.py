from backend.core.simulation.simulator import (
    load_failure_simulator,
)

from backend.core.rootcause.engine import (
    load_root_cause_engine,
)

from backend.core.recommendations.engine import (
    load_recommendation_engine,
)


SCENARIOS = [
    "cooling",
    "tool_wear",
    "power",
    "overstrain",
    "random",
]


def main():

    print("=" * 78)

    print(
        "ROOTCAUSE AI - "
        "FAILURE SIMULATOR TEST"
    )

    print("=" * 78)

    simulator = (
        load_failure_simulator()
    )

    rootcause_engine = (
        load_root_cause_engine()
    )

    recommendation_engine = (
        load_recommendation_engine()
    )

    deterministic_total = 0
    deterministic_correct = 0

    # ---------------------------------------------------------
    # Evaluate scenarios
    # ---------------------------------------------------------

    for number, scenario in enumerate(
        SCENARIOS,
        start=1,
    ):

        simulation = (
            simulator.simulate(
                scenario
            )
        )

        investigation = (
            rootcause_engine
            .investigate(
                simulation[
                    "record"
                ]
            )
        )

        recommendation = (
            recommendation_engine
            .generate(
                investigation
            )
        )

        expected = (
            simulation[
                "expected_failure_code"
            ]
        )

        predicted = (
            investigation[
                "root_cause"
            ][
                "code"
            ]
        )

        deterministic = (
            simulation[
                "deterministic"
            ]
        )

        matched = (
            expected
            == predicted
        )

        # -----------------------------------------------------
        # Strict scoring applies only to deterministic
        # physical scenarios.
        # -----------------------------------------------------

        if deterministic:

            deterministic_total += 1

            if matched:

                deterministic_correct += 1

        # -----------------------------------------------------
        # Display test result
        # -----------------------------------------------------

        print(
            "\n"
            + "=" * 78
        )

        print(
            f"SIMULATION TEST #{number}"
        )

        print(
            f"Scenario: "
            f"{simulation['scenario_name']}"
        )

        print(
            f"Asset: "
            f"{simulation['asset']['id']}"
        )

        print(
            f"Expected failure: "
            f"{expected}"
        )

        print(
            f"Predicted failure: "
            f"{predicted}"
        )

        if deterministic:

            print(
                f"Prediction match: "
                f"{matched}"
            )

        else:

            print(
                "Prediction match: "
                "Not strictly evaluated "
                "(exploratory/unclassified scenario)"
            )

        print(
            f"Confidence: "
            f"{investigation['root_cause']['confidence_percent']}%"
        )

        print(
            f"Diagnostic status: "
            f"{investigation['diagnostic_status']}"
        )

        print(
            f"Severity: "
            f"{recommendation['severity'].upper()}"
        )

        # -----------------------------------------------------
        # Parameter changes
        # -----------------------------------------------------

        print(
            "\nChanged Parameters"
        )

        print(
            "------------------"
        )

        for parameter in (
            simulation[
                "parameters"
            ]
        ):

            print(
                f"{parameter['name']}: "
                f"{parameter['previous']} "
                f"→ "
                f"{parameter['current']} "
                f"{parameter['unit']}"
            )

        # -----------------------------------------------------
        # Ranked causes
        # -----------------------------------------------------

        print(
            "\nTop Root-Cause Candidates"
        )

        print(
            "-------------------------"
        )

        for item in (
            investigation[
                "rankings"
            ][:3]
        ):

            print(
                f"{item['code']} - "
                f"{item['name']}: "
                f"{item['confidence_percent']}%"
            )

        # -----------------------------------------------------
        # Recommendation
        # -----------------------------------------------------

        print(
            "\nTop Recommendation:"
        )

        print(
            recommendation[
                "recommendations"
            ][0][
                "action"
            ]
        )

        # -----------------------------------------------------
        # Exploratory notice
        # -----------------------------------------------------

        if not deterministic:

            print(
                "\nNOTE:"
            )

            print(
                "The unclassified scenario is exploratory. "
                "It is intentionally not required to map "
                "deterministically to RNF."
            )

    # ---------------------------------------------------------
    # Final strict evaluation
    # ---------------------------------------------------------

    accuracy = (
        deterministic_correct
        / deterministic_total
        if deterministic_total
        else 0
    )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "SIMULATION SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        f"Deterministic scenarios correct : "
        f"{deterministic_correct}/"
        f"{deterministic_total}"
    )

    print(
        f"Deterministic demo accuracy     : "
        f"{accuracy:.4f}"
    )

    print(
        "\nUnclassified/random scenario "
        "is excluded from strict accuracy."
    )

    # ---------------------------------------------------------
    # Competition readiness
    # ---------------------------------------------------------

    if (
        deterministic_correct
        == deterministic_total
    ):

        print(
            "\nCOMPETITION DEMO STATUS: READY"
        )

    else:

        print(
            "\nCOMPETITION DEMO STATUS: "
            "NEEDS REVIEW"
        )


if __name__ == "__main__":

    main()