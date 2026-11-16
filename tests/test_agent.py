
import json
from types import SimpleNamespace

import pytest

from app.agent.agent import run_agent


def make_tool_call(call_id, expression):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name="calculator",
            arguments=json.dumps({"expression": expression}),
        ),
    )


def test_agent_returns_response(monkeypatch):
    def mock_generate_completion(messages, tools=None):
        return SimpleNamespace(
            content="Context engineering manages the information an AI model receives.",
            tool_calls=None,
        )

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    result = run_agent("Explain context engineering.")

    assert isinstance(result, str)
    assert len(result.strip()) > 0


def test_agent_rejects_empty_task():
    with pytest.raises(ValueError):
        run_agent("")


def test_agent_supports_multiple_tool_rounds(monkeypatch):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                make_tool_call("call_1", "245 * 18")
            ],
        ),
        SimpleNamespace(
            content="245 multiplied by 18 is 4,410.",
            tool_calls=None,
        ),
    ]

    call_count = 0
    second_round_messages = None

    def mock_generate_completion(messages, tools=None):
        nonlocal call_count, second_round_messages

        call_count += 1

        if call_count == 2:
            second_round_messages = messages

        return responses.pop(0)

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    result = run_agent("Calculate 245 multiplied by 18.")

    assert result == "245 multiplied by 18 is 4,410."
    assert call_count == 2

    tool_message = second_round_messages[-1]

    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"]) == {
        "success": True,
        "result": 4410,
        "attempts": 1,
    }


def test_agent_enforces_total_tool_execution_budget(monkeypatch):
    tool_calls = [
        make_tool_call(f"call_{i}", "2 + 2")
        for i in range(4)
    ]

    call_count = 0

    def mock_generate_completion(messages, tools=None):
        nonlocal call_count
        call_count += 1

        return SimpleNamespace(
            content=None,
            tool_calls=tool_calls,
        )

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    result = run_agent("Perform several calculations.")

    assert "maximum tool execution budget" in result
    assert call_count == 1


def test_agent_returns_tool_error_to_llm(monkeypatch):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                make_tool_call("call_1", "245 ** 18")
            ],
        ),
        SimpleNamespace(
            content="I couldn't perform that calculation because exponentiation is not supported.",
            tool_calls=None,
        ),
    ]

    second_round_messages = None

    def mock_generate_completion(messages, tools=None):
        nonlocal second_round_messages

        if second_round_messages is None:
            return responses.pop(0)

        return responses.pop(0)

    original_mock = mock_generate_completion

    def tracked_mock(messages, tools=None):
        nonlocal second_round_messages

        if len(responses) == 1:
            second_round_messages = messages

        return original_mock(messages, tools)

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        tracked_mock,
    )

    result = run_agent("Calculate 245 raised to the power of 18.")

    assert "exponentiation is not supported" in result

    tool_message = second_round_messages[-1]
    error_result = json.loads(tool_message["content"])

    assert tool_message["role"] == "tool"
    assert error_result["success"] is False
    assert error_result["recoverable"] is False
    assert "Unsupported mathematical operation" in error_result["error"]

