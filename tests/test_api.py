import sqlite3

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.storage.execution_store import ExecutionStore


client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated_execution_store(monkeypatch, tmp_path):
    store = ExecutionStore(str(tmp_path / "test_harnessi.db"))
    monkeypatch.setattr(main, "execution_store", store)
    return store


def test_execute_returns_response_and_events(monkeypatch):
    def fake_run_agent(task, logger):
        logger.log_event("execution_completed", {"status": "completed"})
        return "Test response"

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    response = client.post(
        "/execute",
        json={"task": "Run a test task"},
    )

    assert response.status_code == 200

    body = response.json()
    assert body["response"] == "Test response"
    assert body["execution_id"]
    assert body["events"][-1]["event_type"] == "execution_completed"


def test_execute_rejects_empty_task():
    response = client.post(
        "/execute",
        json={"task": ""},
    )

    assert response.status_code == 422

def test_get_execution_returns_saved_execution(monkeypatch):
    def fake_run_agent(task, logger):
        logger.log_event("execution_completed", {"status": "completed"})
        return "Saved response"

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    execute_response = client.post(
        "/execute",
        json={"task": "Run a test task"},
    )
    execution_id = execute_response.json()["execution_id"]

    history_response = client.get(f"/executions/{execution_id}")

    assert history_response.status_code == 200
    assert history_response.json()["response"] == "Saved response"
    assert history_response.json()["execution_id"] == execution_id


def test_get_unknown_execution_returns_404():
    response = client.get("/executions/unknown-id")

    assert response.status_code == 404

def test_list_executions_returns_recent_executions(monkeypatch):
    def fake_run_agent(task, logger):
        logger.log_event("execution_completed", {"status": "completed"})
        return f"Response for: {task}"

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    first = client.post("/execute", json={"task": "First task"}).json()
    second = client.post("/execute", json={"task": "Second task"}).json()

    response = client.get("/executions")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    assert body[0]["execution_id"] == second["execution_id"]
    assert body[1]["execution_id"] == first["execution_id"]


def test_list_executions_respects_limit(monkeypatch):
    def fake_run_agent(task, logger):
        return f"Response for: {task}"

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    client.post("/execute", json={"task": "First task"})
    client.post("/execute", json={"task": "Second task"})

    response = client.get("/executions?limit=1")

    assert response.status_code == 200
    assert len(response.json()) == 1

def test_evaluate_response_returns_evaluation_result():
    response = client.post(
        "/evaluate",
        json={
            "actual": "The answer is 42.",
            "evaluation_case": {
                "name": "calculator_test",
                "criteria": [
                    {
                        "type": "exact_match",
                        "expected": "The answer is 42.",
                        "weight": 0.6,
                    },
                    {
                        "type": "required_keywords",
                        "keywords": ["42", "answer"],
                        "weight": 0.4,
                    },
                ],
            },
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["evaluation_name"] == "calculator_test"
    assert body["passed"] is True
    assert body["score"] == 1.0


def test_evaluate_rejects_invalid_evaluation_case():
    response = client.post(
        "/evaluate",
        json={
            "actual": "42",
            "evaluation_case": {
                "name": "invalid_case",
                "criteria": [],
            },
        },
    )

    assert response.status_code == 400

def test_evaluate_saved_execution(monkeypatch):
    def fake_run_agent(task, logger):
        logger.log_event(
            "tool_called",
            {"tool_name": "calculator"},
        )
        logger.log_event("execution_completed", {"status": "completed"})
        return "The answer is 42."

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    execution_response = client.post(
        "/execute",
        json={"task": "Calculate 6 times 7"},
    )
    assert execution_response.status_code == 200
    execution = execution_response.json()

    response = client.post(
        f"/executions/{execution['execution_id']}/evaluate",
        json={
            "evaluation_case": {
                "name": "saved_execution_test",
                "criteria": [
                    {
                        "type": "exact_match",
                        "expected": "The answer is 42.",
                        "weight": 0.7,
                    },
                    {
                        "type": "tool_usage",
                        "required_tools": ["calculator"],
                        "expected_call_counts": {"calculator": 1},
                        "weight": 0.3,
                    },
                ],
            }
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["evaluation_name"] == "saved_execution_test"
    assert body["passed"] is True
    assert body["score"] == 1.0

def test_evaluate_saved_execution_returns_404_for_unknown_id():
    response = client.post(
        "/executions/unknown-execution-id/evaluate",
        json={
            "evaluation_case": {
                "name": "saved_execution_test",
                "criteria": [
                    {
                        "type": "required_keywords",
                        "keywords": ["42"],
                        "weight": 1.0,
                    }
                ],
            }
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Execution not found."


def test_evaluate_response_with_evidence_references():
    response = client.post(
        "/evaluate",
        json={
            "actual": "Abuja is the capital of Nigeria.",
            "evaluation_case": {
                "name": "grounded_response_test",
                "criteria": [
                    {
                        "type": "evidence_references",
                        "weight": 1.0,
                    }
                ],
            },
            "evidence": [
                {
                    "source_id": "doc-001",
                    "content": "Abuja is the capital of Nigeria.",
                }
            ],
            "cited_source_ids": ["doc-001"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["evaluation_name"] == "grounded_response_test"
    assert body["passed"] is True
    assert body["score"] == 1.0


def test_execute_persists_failed_execution_and_returns_500(monkeypatch):
    captured = {}

    def fake_run_agent(task, logger):
        captured["execution_id"] = logger.execution_id
        logger.log_event("execution_started", {"task_length": len(task)})
        logger.log_event(
            "execution_failed",
            {"reason": "unexpected_execution_error"},
        )
        raise ConnectionError("LLM unavailable")

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    response = client.post(
        "/execute",
        json={"task": "Run a failing task"},
    )

    assert response.status_code == 500
    execution_id = captured["execution_id"]
    assert execution_id in response.json()["detail"]

    saved_response = client.get(f"/executions/{execution_id}")
    assert saved_response.status_code == 200
    saved_body = saved_response.json()
    assert saved_body["execution_id"] == execution_id
    assert saved_body["response"] == ""
    assert saved_body["events"][-1]["event_type"] == "execution_failed"


def test_get_execution_returns_500_on_storage_error(monkeypatch):
    def fail_get(execution_id):
        raise sqlite3.OperationalError("database unavailable")

    monkeypatch.setattr(main.execution_store, "get", fail_get)

    response = client.get("/executions/some-id")

    assert response.status_code == 500
    assert response.json()["detail"] == "Execution storage unavailable."


def test_evaluate_returns_500_on_unexpected_error(monkeypatch):
    def fail_evaluate(**kwargs):
        raise RuntimeError("LLM judge failed")

    monkeypatch.setattr(main, "run_evaluation_case", fail_evaluate)

    response = client.post(
        "/evaluate",
        json={
            "actual": "Abuja is the capital of Nigeria.",
            "evaluation_case": {
                "name": "judge_failure_test",
                "criteria": [
                    {
                        "type": "semantic_groundedness",
                        "weight": 1.0,
                    }
                ],
            },
            "evidence": [
                {
                    "source_id": "doc-001",
                    "content": "Abuja is the capital of Nigeria.",
                }
            ],
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Evaluation failed due to an internal error."
    )


def test_execute_rejects_whitespace_only_task():
    response = client.post(
        "/execute",
        json={"task": "   "},
    )

    assert response.status_code == 400
    assert "Task cannot be empty." in response.json()["detail"]


def test_list_executions_returns_empty_list_when_no_executions():
    response = client.get("/executions")

    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.parametrize("limit", [0, 101])
def test_list_executions_rejects_invalid_limit(limit):
    response = client.get(f"/executions?limit={limit}")

    assert response.status_code == 422


def test_evaluate_saved_execution_rejects_invalid_evaluation_case(monkeypatch):
    def fake_run_agent(task, logger):
        logger.log_event("execution_completed", {"status": "completed"})
        return "The answer is 42."

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    execution_response = client.post(
        "/execute",
        json={"task": "Calculate 6 times 7"},
    )
    assert execution_response.status_code == 200
    execution_id = execution_response.json()["execution_id"]

    response = client.post(
        f"/executions/{execution_id}/evaluate",
        json={
            "evaluation_case": {
                "name": "invalid_saved_case",
                "criteria": [],
            }
        },
    )

    assert response.status_code == 400


def test_evaluate_saved_execution_with_evidence_references(monkeypatch):
    def fake_run_agent(task, logger):
        logger.log_event("execution_completed", {"status": "completed"})
        return "Abuja is the capital of Nigeria."

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    execution_response = client.post(
        "/execute",
        json={"task": "What is the capital of Nigeria?"},
    )
    assert execution_response.status_code == 200
    execution_id = execution_response.json()["execution_id"]

    response = client.post(
        f"/executions/{execution_id}/evaluate",
        json={
            "evaluation_case": {
                "name": "saved_grounded_test",
                "criteria": [
                    {
                        "type": "evidence_references",
                        "weight": 1.0,
                    }
                ],
            },
            "evidence": [
                {
                    "source_id": "doc-001",
                    "content": "Abuja is the capital of Nigeria.",
                }
            ],
            "cited_source_ids": ["doc-001"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["evaluation_name"] == "saved_grounded_test"
    assert body["passed"] is True
    assert body["score"] == 1.0


def test_root_serves_dashboard_html():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Harnessi" in response.text


def test_execute_persists_task_field(monkeypatch):
    def fake_run_agent(task, logger):
        logger.log_event("execution_completed", {"status": "completed"})
        return "Task persisted"

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    execute_response = client.post(
        "/execute",
        json={"task": "Run a test task"},
    )

    assert execute_response.status_code == 200
    body = execute_response.json()
    assert body["task"] == "Run a test task"

    history_response = client.get(f"/executions/{body['execution_id']}")
    assert history_response.status_code == 200
    assert history_response.json()["task"] == "Run a test task"


def test_get_execution_handles_legacy_record_without_task(isolated_execution_store):
    isolated_execution_store.save({
        "execution_id": "legacy-001",
        "response": "Old response",
        "events": [],
    })

    response = client.get("/executions/legacy-001")

    assert response.status_code == 200
    body = response.json()
    assert body["execution_id"] == "legacy-001"
    assert body["task"] is None
    assert body["response"] == "Old response"
