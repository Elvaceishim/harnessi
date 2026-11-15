
from app.agent.agent import run_agent


def test_agent_returns_response():
    result = run_agent(
        "Explain context engineering in two sentences."
    )

    assert isinstance(result, str)
    assert len(result.strip()) > 0


def test_agent_rejects_empty_task():
    import pytest

    with pytest.raises(ValueError):
        run_agent("")
