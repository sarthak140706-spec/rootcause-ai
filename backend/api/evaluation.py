from fastapi.testclient import TestClient

from backend.api.main import app


client = TestClient(
    app
)


def divider():

    print(
        "=" * 78
    )


def main():

    divider()

    print(
        "ROOTCAUSE AI - API INTEGRATION TEST"
    )

    divider()

    print(
        "\n[1/3] Testing root endpoint..."
    )

    response = client.get(
        "/"
    )

    print(
        "Status:",
        response.status_code
    )

    print(
        "Response:",
        response.json()
    )

    assert (
        response.status_code
        == 200
    )

    print(
        "\n[2/3] Testing health endpoint..."
    )

    response = client.get(
        "/api/health"
    )

    print(
        "Status:",
        response.status_code
    )

    print(
        "Response:",
        response.json()
    )

    assert (
        response.status_code
        == 200
    )

    assert (
        response.json()[
            "status"
        ]
        == "online"
    )

    print(
        "\n[3/3] Testing dashboard endpoint..."
    )

    response = client.get(
        "/api/dashboard"
    )

    print(
        "Status:",
        response.status_code
    )

    dashboard = (
        response.json()
    )

    print(
        "Operational health:",
        dashboard[
            "operational_health"
        ]
    )

    print(
        "Active anomalies:",
        dashboard[
            "active_anomalies"
        ]
    )

    print(
        "Critical issues:",
        dashboard[
            "critical_issues"
        ]
    )

    print(
        "Assets monitored:",
        dashboard[
            "assets_monitored"
        ]
    )

    assert (
        response.status_code
        == 200
    )

    divider()

    print(
        "API FOUNDATION TEST COMPLETED SUCCESSFULLY"
    )

    divider()


if __name__ == "__main__":

    main()