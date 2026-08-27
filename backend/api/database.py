import json
import sqlite3

from pathlib import Path
from typing import Optional
from backend.api.config import settings

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

DATABASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "database"
)

DATABASE_PATH = Path(
    settings.database_path
)


# ============================================================
# DATABASE
# ============================================================

class RootCauseDatabase:

    def __init__(
        self,
        database_path=DATABASE_PATH,
    ):

        self.database_path = Path(
            database_path
        )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    # --------------------------------------------------------
    # Connection helper
    # --------------------------------------------------------

    def _connect(
        self,
    ):

        connection = sqlite3.connect(
            self.database_path,
            timeout=30,
        )

        connection.row_factory = (
            sqlite3.Row
        )

        return connection

    # --------------------------------------------------------
    # Initialize schema
    # --------------------------------------------------------

    def initialize(
        self,
    ):

        with self._connect() as connection:

            cursor = (
                connection.cursor()
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS investigations (
                    incident_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    severity TEXT,
                    asset_id TEXT,
                    asset_name TEXT,
                    root_cause_name TEXT,
                    root_cause_confidence REAL,
                    started_at TEXT,
                    completed_at TEXT,
                    investigation_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_investigations_completed_at
                ON investigations(completed_at)
                """
            )

            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_investigations_severity
                ON investigations(severity)
                """
            )

            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_investigations_asset_id
                ON investigations(asset_id)
                """
            )

            connection.commit()

    # --------------------------------------------------------
    # Save investigation
    # --------------------------------------------------------

    def save_investigation(
        self,
        investigation: dict,
    ):

        incident_id = (
            investigation.get(
                "incident_id"
            )
        )

        if not incident_id:

            raise ValueError(
                "Investigation must contain "
                "an incident_id."
            )

        asset = (
            investigation.get(
                "asset",
                {},
            )
            or {}
        )

        root_cause = (
            investigation.get(
                "root_cause",
                {},
            )
            or {}
        )

        payload = json.dumps(
            investigation,
            ensure_ascii=False,
            default=str,
        )

        with self._connect() as connection:

            connection.execute(
                """
                INSERT INTO investigations (
                    incident_id,
                    status,
                    severity,
                    asset_id,
                    asset_name,
                    root_cause_name,
                    root_cause_confidence,
                    started_at,
                    completed_at,
                    investigation_json,
                    updated_at
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    CURRENT_TIMESTAMP
                )

                ON CONFLICT(incident_id)
                DO UPDATE SET
                    status = excluded.status,
                    severity = excluded.severity,
                    asset_id = excluded.asset_id,
                    asset_name = excluded.asset_name,
                    root_cause_name = excluded.root_cause_name,
                    root_cause_confidence =
                        excluded.root_cause_confidence,
                    started_at = excluded.started_at,
                    completed_at = excluded.completed_at,
                    investigation_json =
                        excluded.investigation_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    incident_id,

                    investigation.get(
                        "status",
                        "completed",
                    ),

                    investigation.get(
                        "severity",
                    ),

                    asset.get(
                        "id",
                    ),

                    asset.get(
                        "name",
                    ),

                    root_cause.get(
                        "name",
                    ),

                    root_cause.get(
                        "confidence",
                        0,
                    ),

                    investigation.get(
                        "started_at",
                    ),

                    investigation.get(
                        "completed_at",
                    ),

                    payload,
                ),
            )

            connection.commit()

        return incident_id

    # --------------------------------------------------------
    # Get single investigation
    # --------------------------------------------------------

    def get_investigation(
        self,
        incident_id: str,
    ) -> Optional[dict]:

        with self._connect() as connection:

            row = connection.execute(
                """
                SELECT investigation_json
                FROM investigations
                WHERE incident_id = ?
                """,
                (
                    incident_id,
                ),
            ).fetchone()

        if row is None:

            return None

        return json.loads(
            row[
                "investigation_json"
            ]
        )

    # --------------------------------------------------------
    # Get all investigations
    # --------------------------------------------------------

    def get_investigations(
        self,
    ) -> list[dict]:

        with self._connect() as connection:

            rows = connection.execute(
                """
                SELECT investigation_json
                FROM investigations
                ORDER BY
                    COALESCE(
                        completed_at,
                        started_at,
                        created_at
                    ) ASC
                """
            ).fetchall()

        return [
            json.loads(
                row[
                    "investigation_json"
                ]
            )
            for row
            in rows
        ]

    # --------------------------------------------------------
    # Count investigations
    # --------------------------------------------------------

    def count_investigations(
        self,
    ) -> int:

        with self._connect() as connection:

            row = connection.execute(
                """
                SELECT COUNT(*) AS total
                FROM investigations
                """
            ).fetchone()

        return int(
            row[
                "total"
            ]
        )

    # --------------------------------------------------------
    # Delete single investigation
    # --------------------------------------------------------

    def delete_investigation(
        self,
        incident_id: str,
    ) -> bool:

        with self._connect() as connection:

            cursor = connection.execute(
                """
                DELETE FROM investigations
                WHERE incident_id = ?
                """,
                (
                    incident_id,
                ),
            )

            connection.commit()

            return (
                cursor.rowcount
                > 0
            )

    # --------------------------------------------------------
    # Clear all investigations
    # --------------------------------------------------------

    def clear_investigations(
        self,
    ):

        with self._connect() as connection:

            connection.execute(
                """
                DELETE FROM investigations
                """
            )

            connection.commit()


# ============================================================
# SHARED DATABASE INSTANCE
# ============================================================

database = RootCauseDatabase()