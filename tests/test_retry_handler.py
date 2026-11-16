
from unittest.mock import Mock, patch

from app.harness.retry_handler import execute_with_retry


def test_successful_execution():
    function = Mock(return_value=442)

    result = execute_with_retry(
        function=function,
        arguments={},
        retry_safe=True,
    )

    assert result["success"] is True
    assert result["result"] == 442
    assert result["attempts"] == 1
    function.assert_called_once()


def test_retries_after_transient_error():
    function = Mock(
        side_effect=[
            TimeoutError("Request timed out"),
            442,
        ]
    )

    with patch("app.harness.retry_handler.time.sleep"):
        result = execute_with_retry(
            function=function,
            arguments={},
            retry_safe=True,
        )

    assert result["success"] is True
    assert result["result"] == 442
    assert result["attempts"] == 2
    assert function.call_count == 2


def test_stops_after_maximum_attempts():
    function = Mock(
        side_effect=TimeoutError("Request timed out")
    )

    with patch("app.harness.retry_handler.time.sleep"):
        result = execute_with_retry(
            function=function,
            arguments={},
            retry_safe=True,
        )

    assert result["success"] is False
    assert result["attempts"] == 3
    assert function.call_count == 3
    assert result["retry_allowed"] is True


def test_does_not_retry_when_tool_is_not_retry_safe():
    function = Mock(
        side_effect=TimeoutError("Request timed out")
    )

    result = execute_with_retry(
        function=function,
        arguments={},
        retry_safe=False,
    )

    assert result["success"] is False
    assert result["attempts"] == 1
    function.assert_called_once()


def test_does_not_retry_validation_errors():
    function = Mock(
        side_effect=ValueError("Invalid expression")
    )

    result = execute_with_retry(
        function=function,
        arguments={},
        retry_safe=True,
    )

    assert result["success"] is False
    assert result["attempts"] == 1
    assert result["error_type"] == "validation"
    function.assert_called_once()
