import json
import sqlite3
from contextlib import closing
from pathlib import Path


class ExecutionStore:
    def __init__(self, database_path: str = "data/harnessi.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS executions (
                        execution_id TEXT PRIMARY KEY,
                        execution_json TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

    def save(self, execution: dict) -> None:
        execution_id = execution.get("execution_id")

        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError(
                "Execution must contain a non-empty 'execution_id'."
            )

        with closing(self._connect()) as connection:
            try:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO executions (execution_id, execution_json)
                        VALUES (?, ?)
                        """,
                        (
                            execution_id,
                            json.dumps(execution),
                        ),
                    )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"Execution '{execution_id}' already exists."
                ) from exc

    def get(self, execution_id: str) -> dict | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT execution_json
                FROM executions
                WHERE execution_id = ?
                """,
                (execution_id,),
            ).fetchone()

        if row is None:
            return None

        return json.loads(row["execution_json"])

    def list_recent(self, limit: int = 20) -> list[dict]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Limit must be a positive integer.")

        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT execution_json
                FROM executions
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [json.loads(row["execution_json"]) for row in rows]
