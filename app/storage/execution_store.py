import json
import sqlite3
from pathlib import Path


class ExecutionStore:
    def __init__(self, database_path: str = "data/harnessi.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        with self._connect() as connection:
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
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO executions (execution_id, execution_json)
                VALUES (?, ?)
                """,
                (
                    execution["execution_id"],
                    json.dumps(execution),
                ),
            )

    def get(self, execution_id: str) -> dict | None:
        with self._connect() as connection:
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
        with self._connect() as connection:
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
