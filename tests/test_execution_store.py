import pytest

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


def test_list_recent_returns_empty_list_when_store_is_empty(tmp_path):
    store = ExecutionStore(str(tmp_path / "executions.db"))

    assert store.list_recent() == []


def test_list_recent_respects_limit(tmp_path):
    store = ExecutionStore(str(tmp_path / "executions.db"))
    for i in range(1, 4):
        store.save({
            "execution_id": f"execution-00{i}",
            "response": f"Response {i}",
            "events": [],
        })

    results = store.list_recent(limit=2)

    assert [item["execution_id"] for item in results] == [
        "execution-003",
        "execution-002",
    ]


@pytest.mark.parametrize("invalid_limit", [0, -1, True])
def test_list_recent_rejects_invalid_limit(tmp_path, invalid_limit):
    store = ExecutionStore(str(tmp_path / "executions.db"))

    with pytest.raises(ValueError, match="positive integer"):
        store.list_recent(limit=invalid_limit)


def test_save_rejects_duplicate_execution_id(tmp_path):
    store = ExecutionStore(str(tmp_path / "executions.db"))
    original = {
        "execution_id": "execution-001",
        "response": "Original response",
        "events": [],
    }
    duplicate = {
        "execution_id": "execution-001",
        "response": "Overwritten response",
        "events": [],
    }

    store.save(original)

    with pytest.raises(ValueError, match="already exists"):
        store.save(duplicate)

    assert store.get("execution-001") == original


@pytest.mark.parametrize("bad_id", [None, "", "   "])
def test_save_rejects_missing_execution_id(tmp_path, bad_id):
    store = ExecutionStore(str(tmp_path / "executions.db"))
    execution = {"response": "Missing ID", "events": []}
    if bad_id is not None:
        execution["execution_id"] = bad_id

    with pytest.raises(ValueError, match="execution_id"):
        store.save(execution)


def test_persistence_across_store_instances(tmp_path):
    db_path = str(tmp_path / "executions.db")
    execution = {
        "execution_id": "execution-persistent",
        "response": "Survived restart",
        "events": [{"event_type": "execution_completed"}],
    }

    first_store = ExecutionStore(db_path)
    first_store.save(execution)

    reopened_store = ExecutionStore(db_path)

    assert reopened_store.get("execution-persistent") == execution
    assert reopened_store.list_recent() == [execution]