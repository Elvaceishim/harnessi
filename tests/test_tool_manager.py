
import pytest

from app.harness.tool_manager import ToolManager
from app.tools.calculator import evaluate_expression


@pytest.fixture
def manager():
    tool_manager = ToolManager()
    tool_manager.register_tool(
        "calculator",
        evaluate_expression,
    )
    return tool_manager


def test_register_tool(manager):
    assert "calculator" in manager.tools


def test_execute_permitted_tool(manager):
    manager.grant_permission("calculator")

    result = manager.execute(
        "calculator",
        {"expression": "10 + 5"},
    )

    assert result == 15


def test_reject_unregistered_tool(manager):
    with pytest.raises(ValueError):
        manager.execute("browser", {})


def test_reject_unauthorised_tool(manager):
    with pytest.raises(PermissionError):
        manager.execute(
            "calculator",
            {"expression": "10 + 5"},
        )


def test_reject_duplicate_registration(manager):
    with pytest.raises(ValueError):
        manager.register_tool(
            "calculator",
            evaluate_expression,
        )


def test_reject_permission_for_unregistered_tool(manager):
    with pytest.raises(ValueError):
        manager.grant_permission("browser")


def test_register_tool_as_retry_safe(manager):
    manager.register_tool(
        "safe_calculator",
        evaluate_expression,
        retry_safe=True,
    )

    assert manager.is_retry_safe("safe_calculator") is True


def test_tools_are_not_retry_safe_by_default(manager):
    assert manager.is_retry_safe("calculator") is False


@pytest.mark.parametrize("timeout", [0, -1])
def test_reject_non_positive_timeout_for_isolated_tool(manager, timeout):
    with pytest.raises(ValueError, match="greater than zero"):
        manager.register_tool(
            "isolated_calc",
            evaluate_expression,
            isolated=True,
            timeout_seconds=timeout,
        )


def test_isolated_tool_propagates_exception():
    tool_manager = ToolManager()
    tool_manager.register_tool(
        "calculator",
        evaluate_expression,
        isolated=True,
        timeout_seconds=5,
    )
    tool_manager.grant_permission("calculator")

    with pytest.raises(ValueError, match="Unsupported mathematical operation"):
        tool_manager.execute(
            "calculator",
            {"expression": "2 ** 5"},
        )
