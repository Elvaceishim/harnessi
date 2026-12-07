
from app.agent.agent import create_tool_manager, execute_tool
from unittest.mock import patch

import time

def test_successful_tool_execution():
    manager = create_tool_manager()

    result = execute_tool(
        manager,
        "calculator",
        {"expression": "245 * 18"},
    )

    assert result == {
        "success": True,
        "result": 4410,
        "attempts": 1,
    }


def test_tool_execution_handles_invalid_expression():
    manager = create_tool_manager()

    result = execute_tool(
        manager,
        "calculator",
        {"expression": "245 ** 18"},
    )

    assert result["success"] is False
    assert result["error_type"] == "validation"
    assert result["recoverable"] is False
    assert result["attempts"] == 1
    assert "Unsupported mathematical operation" in result["error"]


def test_tool_execution_handles_permission_error():
    manager = create_tool_manager()
    manager.allowed_tools.clear()

    result = execute_tool(
        manager,
        "calculator",
        {"expression": "245 * 18"},
    )

    assert result["success"] is False
    assert result["error_type"] == "permission"
    assert result["recoverable"] is False
    assert result["attempts"] == 0
    assert "Permission denied" in result["error"]


def test_tool_execution_handles_internal_error():
    manager = create_tool_manager()

    def broken_tool(expression: str):
        raise RuntimeError("Sensitive internal details")

    manager.register_tool("broken_tool", broken_tool)
    manager.grant_permission("broken_tool")

    result = execute_tool(
        manager,
        "broken_tool",
        {"expression": "test"},
    )

    assert result["success"] is False
    assert result["error_type"] == "internal"
    assert result["recoverable"] is False
    assert result["attempts"] == 1
    assert result["error"] == (
        "Tool execution failed due to an internal error."
    )
    assert "Sensitive internal details" not in result["error"]

def test_non_retry_safe_tool_does_not_retry_transient_failure():
    manager = create_tool_manager()

    attempts = {"count": 0}

    def unreliable_tool(expression: str):
        attempts["count"] += 1

        if attempts["count"] == 1:
            raise TimeoutError("Temporary timeout")

        return 442

    manager.register_tool("unreliable_tool", unreliable_tool)
    manager.grant_permission("unreliable_tool")

    with patch("app.harness.retry_handler.time.sleep"):
        result = execute_tool(
            manager,
            "unreliable_tool",
            {"expression": "245 * 18"},
        )

    assert result["success"] is False
    assert result["error_type"] == "transient"
    assert result["attempts"] == 1
    assert attempts["count"] == 1


def test_retry_safe_tool_succeeds_after_transient_failure():
    manager = create_tool_manager()

    attempts = {"count": 0}

    def unreliable_tool(expression: str):
        attempts["count"] += 1

        if attempts["count"] == 1:
            raise TimeoutError("Temporary timeout")

        return 442

    manager.register_tool(
        "unreliable_tool",
        unreliable_tool,
        retry_safe=True,
    )
    manager.grant_permission("unreliable_tool")

    with patch("app.harness.retry_handler.time.sleep"):
        result = execute_tool(
            manager,
            "unreliable_tool",
            {"expression": "245 * 18"},
        )

    assert result["success"] is True
    assert result["result"] == 442
    assert result["attempts"] == 2
    assert attempts["count"] == 2

def slow_tool(expression: str):
    time.sleep(2)
    return 123


def test_isolated_tool_times_out():
    manager = create_tool_manager()

    manager.register_tool(
        "slow_tool",
        slow_tool,
        isolated=True,
        timeout_seconds=0.1,
    )
    manager.grant_permission("slow_tool")

    result = execute_tool(
        manager,
        "slow_tool",
        {"expression": "test"},
    )

    assert result["success"] is False
    assert result["error_type"] == "transient"
    assert result["attempts"] == 1
    assert "timeout" in result["error"].lower()