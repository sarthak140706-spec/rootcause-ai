import pandas as pd

from backend.core.anomaly.config import (
    PROCESSED_DATA_PATH,
    NUMERIC_FEATURES,
)

from backend.core.evidence.engine import (
    load_evidence_engine,
)


def evaluate_evidence_engine():

    print("=" * 70)
    print("ROOTCAUSE AI - EVIDENCE ENGINE TEST")
    print("=" * 70)

    df = pd.read_csv(
        PROCESSED_DATA_PATH
    )

    engine = load_evidence_engine()

    failures = df[
        df["Machine failure"] == 1
    ].head(5)

    for number, (_, row) in enumerate(
        failures.iterrows(),
        start=1,
    ):

        record = {
            feature: row[feature]
            for feature in NUMERIC_FEATURES
        }

        record["Type"] = row["Type"]
        record["UDI"] = int(row["UDI"])

        result = engine.investigate(
            record
        )

        print(
            f"\n{'=' * 70}"
        )

        print(
            f"FAILURE TEST #{number}"
        )

        print(
            f"UDI: {int(row['UDI'])}"
        )

        print(
            f"Anomaly detected: "
            f"{result['anomaly']['is_anomaly']}"
        )

        print(
            f"Anomaly score: "
            f"{result['anomaly']['anomaly_score']}"
        )

        print(
            f"Dominant parameter: "
            f"{result['dominant_parameter']}"
        )

        print("\nEvidence:")

        if not result["evidence"]:
            print(
                "  No strong evidence generated."
            )

        for evidence in result[
            "evidence"
        ]:

            print(
                f"  [{evidence['type'].upper()}] "
                f"{evidence['description']}"
            )

        print(
            "\nHistorical failure ratio: "
            f"{result['historical']['historical_failure_ratio']}"
        )


if __name__ == "__main__":
    evaluate_evidence_engine()