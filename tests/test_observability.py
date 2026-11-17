
from datetime import datetime
from uuid import UUID

from app.observability.logger import ExecutionLogger


def test_logger_generates_unique_execution_id():
    logger = ExecutionLogger()

    UUID(logger.execution_id)


def test_logger_accepts_custom_execution_id():
    logger = ExecutionLogger(execution_id="test-execution-001")

    assert logger.execution_id == "test-execution-001"


def test_log_event_records_event_details():
    logger = ExecutionLogger()

    event = logger.log_event(
        "tool_called",
        {"tool_name": "calculator"},
    )

    assert event["execution_id"] == logger.execution_id
    assert event["event_type"] == "tool_called"
    assert event["details"]["tool_name"] == "calculator"


def test_log_event_records_utc_timestamp():
    logger = ExecutionLogger()

    event = logger.log_event("execution_started")

    timestamp = datetime.fromisoformat(event["timestamp"])

    assert timestamp.tzinfo is not None


def test_get_events_returns_recorded_events():
    logger = ExecutionLogger()

    logger.log_event("execution_started")
    logger.log_event("execution_completed")

    events = logger.get_events()

    assert len(events) == 2
    assert events[0]["event_type"] == "execution_started"
    assert events[1]["event_type"] == "execution_completed"


def test_get_events_returns_a_copy():
    logger = ExecutionLogger()

    logger.log_event("execution_started")

    events = logger.get_events()
    events.clear()

    assert len(logger.get_events()) == 1


def test_log_event_returns_independent_event_copy():
    logger = ExecutionLogger()

    event = logger.log_event(
        "tool_called",
        {"tool_name": "calculator"},
    )

    event["details"]["tool_name"] = "modified"

    stored_events = logger.get_events()

    assert stored_events[0]["details"]["tool_name"] == "calculator"


def test_get_events_returns_deep_copy():
    logger = ExecutionLogger()

    logger.log_event(
        "tool_called",
        {"tool_name": "calculator"},
    )

    events = logger.get_events()
    events[0]["details"]["tool_name"] = "modified"

    stored_events = logger.get_events()

    assert stored_events[0]["details"]["tool_name"] == "calculator"
