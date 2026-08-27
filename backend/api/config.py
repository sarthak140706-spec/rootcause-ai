import os

from pathlib import Path


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)


class Settings:

    def __init__(self):

        self.app_name = os.getenv(
            "ROOTCAUSE_APP_NAME",
            "RootCause AI",
        )

        self.environment = os.getenv(
            "ROOTCAUSE_ENV",
            "development",
        )

        self.host = os.getenv(
            "ROOTCAUSE_HOST",
            "0.0.0.0",
        )

        self.port = int(
            os.getenv(
                "ROOTCAUSE_PORT",
                "8000",
            )
        )

        self.frontend_origin = os.getenv(
            "ROOTCAUSE_FRONTEND_ORIGIN",
            "http://localhost:5173",
        )

        self.database_path = os.getenv(
            "ROOTCAUSE_DATABASE_PATH",
            str(
                PROJECT_ROOT
                / "data"
                / "database"
                / "rootcause_ai.db"
            ),
        )

        self.debug = (
            os.getenv(
                "ROOTCAUSE_DEBUG",
                "true",
            ).lower()
            == "true"
        )


settings = Settings()