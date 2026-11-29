from app.storage.execution_store import ExecutionStore


def test_save_and_get_execution(tmp_path):
    store = ExecutionStore(str(tmp_path / "executions.db"))
    execution = {
        "execution_id": "execution-001",
        "response": "Test response",
        "events": [{"event_type": "completed"}],
    }

    store.save(execution)

    assert store.get("execution-001") == execution


def test_get_unknown_execution_returns_none(tmp_path):
    store = ExecutionStore(str(tmp_path / "executions.db"))

    assert store.get("unknown-id") is None


def test_list_recent_executions_returns_newest_first(tmp_path):
    store = ExecutionStore(str(tmp_path / "executions.db"))
    first = {
        "execution_id": "execution-001",
        "response": "First",
        "events": [],
    }
    second = {
        "execution_id": "execution-002",
        "response": "Second",
        "events": [],
    }

    store.save(first)
    store.save(second)

    results = store.list_recent()

    assert [item["execution_id"] for item in results] == [
        "execution-002",
        "execution-001",
    ]