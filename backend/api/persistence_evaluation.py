import uuid

from datetime import datetime

from backend.api.database import (
    RootCauseDatabase,
    DATABASE_PATH,
)


def main():

    print(
        "=" * 78
    )

    print(
        "ROOTCAUSE AI - SQLITE "
        "PERSISTENCE TEST"
    )

    print(
        "=" * 78
    )

    database = (
        RootCauseDatabase()
    )

    print(
        f"\nDatabase:\n"
        f"{DATABASE_PATH}"
    )

    print(
        "\n[1/5] Creating test investigation..."
    )

    incident_id = (
        "RC-TEST-"
        + uuid.uuid4()
        .hex[:6]
        .upper()
    )

    now = (
        datetime.now()
        .isoformat(
            timespec="seconds"
        )
    )

    investigation = {
        "incident_id":
            incident_id,

        "status":
            "completed",

        "severity":
            "high",

        "asset": {
            "id":
                "MC-TEST",

            "name":
                "Persistence Test Machine",
        },

        "anomaly": {
            "parameter":
                "Torque [Nm]",

            "previous_value":
                40.0,

            "current_value":
                60.0,

            "anomaly_score":
                0.85,
        },

        "root_cause": {
            "name":
                "Persistence Test Failure",

            "confidence":
                0.75,
        },

        "alternative_causes":
            [],

        "evidence":
            [],

        "xai":
            [],

        "recommendations":
            [],

        "agents":
            [],

        "started_at":
            now,

        "completed_at":
            now,
    }

    print(
        "[2/5] Saving investigation..."
    )

    database.save_investigation(
        investigation
    )

    print(
        f"Saved: {incident_id}"
    )

    print(
        "[3/5] Creating new database "
        "connection..."
    )

    second_instance = (
        RootCauseDatabase()
    )

    print(
        "[4/5] Reloading investigation..."
    )

    restored = (
        second_instance
        .get_investigation(
            incident_id
        )
    )

    if restored is None:

        raise RuntimeError(
            "Persistence test failed: "
            "investigation was not restored."
        )

    if (
        restored[
            "incident_id"
        ]
        != incident_id
    ):

        raise RuntimeError(
            "Persistence test failed: "
            "incident IDs do not match."
        )

    print(
        f"Restored: "
        f"{restored['incident_id']}"
    )

    print(
        f"Asset   : "
        f"{restored['asset']['name']}"
    )

    print(
        f"Cause   : "
        f"{restored['root_cause']['name']}"
    )

    print(
        "[5/5] Removing test record..."
    )

    second_instance.delete_investigation(
        incident_id
    )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "SQLITE PERSISTENCE TEST "
        "COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":

    main()