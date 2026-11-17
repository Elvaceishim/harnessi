from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4


class ExecutionLogger:
    """Record structured events during an agent execution."""

    def __init__(self, execution_id: str | None = None):
        self.execution_id = execution_id or str(uuid4())
        self.events: list[dict] = []

    def log_event(
        self,
        event_type: str,
        details: dict | None = None,
    ) -> dict:
        """Record an event with a timestamp and execution ID."""

        event = {
            "execution_id": self.execution_id,
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "details": details or {},
        }

        self.events.append(deepcopy(event))

        return deepcopy(event)

    def get_events(self) -> list[dict]:
        """Return all events recorded for this execution."""

        return deepcopy(self.events)
