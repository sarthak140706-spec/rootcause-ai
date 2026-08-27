from threading import RLock

from backend.api.database import (
    database,
)


class ApplicationState:

    def __init__(
        self,
    ):

        self._lock = RLock()

        # ====================================================
        # Runtime-only state
        # ====================================================

        self.current_dataset = None
        self.current_dataset_path = None
        self.last_simulation = None

        # ====================================================
        # Persistent SQLite database
        # ====================================================

        self.database = database

    # ========================================================
    # INVESTIGATIONS
    # ========================================================

    def add_investigation(
        self,
        investigation: dict,
    ):

        with self._lock:

            self.database.save_investigation(
                investigation
            )

        return investigation

    # --------------------------------------------------------
    # Compatibility alias
    # --------------------------------------------------------

    def save_investigation(
        self,
        investigation: dict,
    ):

        return self.add_investigation(
            investigation
        )

    # --------------------------------------------------------
    # Get one investigation
    # --------------------------------------------------------

    def get_investigation(
        self,
        incident_id: str,
    ):

        with self._lock:

            return (
                self.database
                .get_investigation(
                    incident_id
                )
            )

    # --------------------------------------------------------
    # Get investigations as list
    # --------------------------------------------------------

    def get_investigations(
        self,
    ):

        with self._lock:

            return (
                self.database
                .get_investigations()
            )

    # --------------------------------------------------------
    # IMPORTANT:
    # main.py currently calls get_all_investigations()
    # so preserve that original API contract.
    # --------------------------------------------------------

    def get_all_investigations(
        self,
    ):

        return self.get_investigations()

    # --------------------------------------------------------
    # Backwards-compatible dictionary property
    # --------------------------------------------------------

    @property
    def investigations(
        self,
    ):

        records = (
            self.get_investigations()
        )

        return {
            record["incident_id"]: record
            for record in records
            if record.get("incident_id")
        }

    # --------------------------------------------------------
    # Count investigations
    # --------------------------------------------------------

    def investigation_count(
        self,
    ):

        with self._lock:

            return (
                self.database
                .count_investigations()
            )

    # --------------------------------------------------------
    # Delete one investigation
    # --------------------------------------------------------

    def delete_investigation(
        self,
        incident_id: str,
    ):

        with self._lock:

            return (
                self.database
                .delete_investigation(
                    incident_id
                )
            )

    # --------------------------------------------------------
    # Clear all investigations
    # --------------------------------------------------------

    def clear_investigations(
        self,
    ):

        with self._lock:

            self.database.clear_investigations()

    # ========================================================
    # DATASET STATE
    # ========================================================

    def set_dataset(
        self,
        dataset,
        path=None,
    ):

        with self._lock:

            self.current_dataset = dataset
            self.current_dataset_path = path

    def get_dataset(
        self,
    ):

        with self._lock:

            return self.current_dataset

    def get_dataset_path(
        self,
    ):

        with self._lock:

            return self.current_dataset_path

    # ========================================================
    # SIMULATION STATE
    # ========================================================

    def set_simulation(
        self,
        simulation,
    ):

        with self._lock:

            self.last_simulation = simulation

    def get_simulation(
        self,
    ):

        with self._lock:

            return self.last_simulation


# ============================================================
# GLOBAL APPLICATION STATE
# ============================================================

app_state = ApplicationState()