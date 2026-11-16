
import pytest

from app.agent.agent import validate_tool_arguments


def test_accepts_valid_calculator_arguments():
    result = validate_tool_arguments(
        "calculator",
        '{"expression": "245 * 18"}',
    )

    assert result == {"expression": "245 * 18"}


def test_rejects_unknown_tool():
    with pytest.raises(ValueError, match="Unsupported tool"):
        validate_tool_arguments(
            "file_deletion",
            '{"expression": "245 * 18"}',
        )


def test_rejects_invalid_json():
    with pytest.raises(ValueError, match="valid JSON"):
        validate_tool_arguments(
            "calculator",
            '{"expression": "245 * 18"',
        )


def test_rejects_non_object_arguments():
    with pytest.raises(ValueError, match="JSON object"):
        validate_tool_arguments(
            "calculator",
            '["245 * 18"]',
        )


def test_rejects_unexpected_arguments():
    with pytest.raises(ValueError, match="exactly one argument"):
        validate_tool_arguments(
            "calculator",
            '{"expression": "245 * 18", "command": "delete"}',
        )


def test_rejects_empty_expression():
    with pytest.raises(ValueError, match="non-empty string"):
        validate_tool_arguments(
            "calculator",
            '{"expression": "   "}',
        )


def test_rejects_non_string_expression():
    with pytest.raises(ValueError, match="non-empty string"):
        validate_tool_arguments(
            "calculator",
            '{"expression": 4410}',
        )
