from fastapi.testclient import TestClient

import app.main as main


client = TestClient(main.app)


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