
import json
from types import SimpleNamespace

import pytest

from app.agent.agent import run_agent
from app.observability.logger import ExecutionLogger
from app.harness.tool_manager import ToolManager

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


def test_agent_records_successful_execution_events(monkeypatch):
    def mock_generate_completion(messages, tools=None):
        return SimpleNamespace(
            content="The answer is 42.",
            tool_calls=None,
        )

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    logger = ExecutionLogger()

    result = run_agent(
        "What is the answer?",
        logger=logger,
    )

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]

    assert result == "The answer is 42."
    assert event_types == [
        "execution_started",
        "execution_completed",
    ]

    assert all(
        event["execution_id"] == logger.execution_id
        for event in events
    )


def test_agent_records_successful_tool_execution(monkeypatch):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                make_tool_call("call_1", "245 * 18")
            ],
        ),
        SimpleNamespace(
            content="The answer is 4410.",
            tool_calls=None,
        ),
    ]

    def mock_generate_completion(messages, tools=None):
        return responses.pop(0)

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    logger = ExecutionLogger()

    result = run_agent(
        "Calculate 245 multiplied by 18.",
        logger=logger,
    )

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]

    assert result == "The answer is 4410."

    assert event_types == [
        "execution_started",
        "tool_called",
        "tool_succeeded",
        "execution_completed",
    ]

    tool_success = events[2]

    assert tool_success["details"]["tool_name"] == "calculator"
    assert tool_success["details"]["attempts"] == 1


def test_agent_records_failed_tool_execution(monkeypatch):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                make_tool_call("call_1", "245 ** 18")
            ],
        ),
        SimpleNamespace(
            content="Exponentiation is not supported.",
            tool_calls=None,
        ),
    ]

    def mock_generate_completion(messages, tools=None):
        return responses.pop(0)

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    logger = ExecutionLogger()

    result = run_agent(
        "Calculate 245 raised to the power of 18.",
        logger=logger,
    )

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]

    assert result == "Exponentiation is not supported."

    assert event_types == [
        "execution_started",
        "tool_called",
        "tool_failed",
        "execution_completed",
    ]

    tool_failure = events[2]

    assert tool_failure["details"]["tool_name"] == "calculator"
    assert tool_failure["details"]["error_type"] == "validation"


def test_agent_records_tool_retry_event(monkeypatch):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[
                make_tool_call("call_1", "245 * 18")
            ],
        ),
        SimpleNamespace(
            content="The answer is 4410.",
            tool_calls=None,
        ),
    ]

    def mock_generate_completion(messages, tools=None):
        return responses.pop(0)

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    # Simulate a transient failure followed by success.
    attempts = 0

    def flaky_calculator(expression):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise ConnectionError("Temporary connection failure")

        return 4410

    manager = ToolManager()
    manager.register_tool(
        "calculator",
        flaky_calculator,
        retry_safe=True,
    )
    manager.grant_permission("calculator")

    monkeypatch.setattr(
        "app.agent.agent.create_tool_manager",
        lambda: manager,
    )

    # Avoid waiting for the real retry delay.
    monkeypatch.setattr(
        "app.harness.retry_handler.time.sleep",
        lambda seconds: None,
    )

    logger = ExecutionLogger()

    result = run_agent(
        "Calculate 245 multiplied by 18.",
        logger=logger,
    )

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]

    assert result == "The answer is 4410."
    assert attempts == 2

    assert event_types == [
        "execution_started",
        "tool_called",
        "tool_retry",
        "tool_succeeded",
        "execution_completed",
    ]

    retry_event = events[2]

    assert retry_event["details"] == {
        "tool_name": "calculator",
        "attempt": 1,
        "error_type": "transient",
    }

    assert events[3]["details"]["attempts"] == 2


def test_agent_records_unexpected_execution_failure(monkeypatch):
    def mock_generate_completion(messages, tools=None):
        raise ConnectionError("LLM connection failed")

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    logger = ExecutionLogger()

    with pytest.raises(
        ConnectionError,
        match="LLM connection failed",
    ):
        run_agent(
            "Explain context engineering.",
            logger=logger,
        )

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]

    assert event_types == [
        "execution_started",
        "execution_failed",
    ]

    failure_event = events[1]

    assert failure_event["details"]["reason"] == (
        "unexpected_execution_error"
    )
    assert failure_event["details"]["tool_calls"] == 0
    assert failure_event["details"]["duration_seconds"] >= 0

    assert all(
        event["execution_id"] == logger.execution_id
        for event in events
    )


def test_agent_records_tool_budget_failure(monkeypatch):
    tool_calls = [
        make_tool_call(f"call_{i}", "2 + 2")
        for i in range(4)
    ]

    def mock_generate_completion(messages, tools=None):
        return SimpleNamespace(
            content=None,
            tool_calls=tool_calls,
        )

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    logger = ExecutionLogger()

    result = run_agent(
        "Perform several calculations.",
        logger=logger,
    )

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]

    assert "maximum tool execution budget" in result

    assert event_types[-1] == "execution_failed"

    failure_event = events[-1]

    assert failure_event["details"]["reason"] == (
        "tool_execution_budget_exceeded"
    )
    assert failure_event["details"]["tool_calls"] == 3
    assert failure_event["details"]["duration_seconds"] >= 0

def test_agent_stops_when_context_budget_is_exceeded(monkeypatch):
    from app.context.manager import ContextManager

    def mock_generate_completion(messages, tools=None):
        pytest.fail("LLM should not be called when context exceeds its budget")

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    monkeypatch.setattr(
        "app.agent.agent.ContextManager",
        lambda: ContextManager(max_context_tokens=1),
    )

    logger = ExecutionLogger()

    result = run_agent(
        "Explain context engineering.",
        logger=logger,
    )

    assert "context budget was exceeded" in result

    events = logger.get_events()
    assert events[-1]["event_type"] == "execution_failed"
    assert events[-1]["details"]["reason"] == "context_budget_exceeded"
    assert events[-1]["details"]["tool_calls"] == 0

def test_agent_does_not_execute_tool_when_approval_is_rejected(monkeypatch):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[make_tool_call("call_approval", "2 + 2")],
        ),
        SimpleNamespace(
            content="The calculation was not run because approval was denied.",
            tool_calls=None,
        ),
    ]

    observed_approval = {}

    def mock_generate_completion(messages, tools=None):
        return responses.pop(0)

    def reject_tool(tool_name, arguments):
        observed_approval["tool_name"] = tool_name
        observed_approval["arguments"] = arguments
        return False

    def unexpected_tool_execution(*args, **kwargs):
        pytest.fail("A rejected tool call must not execute")

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )
    monkeypatch.setattr(
        "app.agent.agent.execute_tool",
        unexpected_tool_execution,
    )

    logger = ExecutionLogger()

    result = run_agent(
        "Calculate 2 + 2.",
        logger=logger,
        approval_callback=reject_tool,
    )

    assert result == "The calculation was not run because approval was denied."
    assert observed_approval == {
        "tool_name": "calculator",
        "arguments": {"expression": "2 + 2"},
    }

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]
    assert "tool_approval_rejected" in event_types
    assert "tool_failed" in event_types
    tool_failed_event = next(
        event for event in events if event["event_type"] == "tool_failed"
    )
    assert tool_failed_event["details"]["error_type"] == "approval_rejected"


def test_agent_executes_tool_when_approval_is_granted(monkeypatch):
    responses = [
        SimpleNamespace(
            content=None,
            tool_calls=[make_tool_call("call_approved", "2 + 2")],
        ),
        SimpleNamespace(
            content="The answer is 4.",
            tool_calls=None,
        ),
    ]

    observed_approval = {}

    def mock_generate_completion(messages, tools=None):
        return responses.pop(0)

    def approve_tool(tool_name, arguments):
        observed_approval["tool_name"] = tool_name
        observed_approval["arguments"] = arguments
        return True

    monkeypatch.setattr(
        "app.agent.agent.generate_completion",
        mock_generate_completion,
    )

    logger = ExecutionLogger()

    result = run_agent(
        "Calculate 2 + 2.",
        logger=logger,
        approval_callback=approve_tool,
    )

    assert result == "The answer is 4."
    assert observed_approval == {
        "tool_name": "calculator",
        "arguments": {"expression": "2 + 2"},
    }

    events = logger.get_events()
    event_types = [event["event_type"] for event in events]
    assert "tool_called" in event_types
    assert "tool_succeeded" in event_types
    assert "tool_approval_rejected" not in event_types