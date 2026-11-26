
import pytest

from app.context.manager import ContextManager


def test_context_manager_initialises_with_default_budget():
    manager = ContextManager()

    assert manager.max_context_tokens == 8000
    assert manager.messages == []


def test_context_manager_accepts_custom_budget():
    manager = ContextManager(max_context_tokens=4000)

    assert manager.max_context_tokens == 4000


def test_context_manager_rejects_invalid_budget():
    with pytest.raises(ValueError):
        ContextManager(max_context_tokens=0)


def test_context_manager_rejects_invalid_chars_per_token():
    with pytest.raises(ValueError):
        ContextManager(chars_per_token=0)


def test_add_message_stores_message():
    manager = ContextManager()

    message = {
        "role": "user",
        "content": "Calculate 5 + 5.",
    }

    manager.add_message(message)

    assert manager.messages == [message]


def test_add_message_rejects_non_dictionary():
    manager = ContextManager()

    with pytest.raises(ValueError):
        manager.add_message("Invalid message")


def test_add_message_rejects_missing_role():
    manager = ContextManager()

    with pytest.raises(ValueError):
        manager.add_message({"content": "Hello"})


def test_get_messages_returns_copy():
    manager = ContextManager()

    manager.add_message({
        "role": "user",
        "content": "Hello",
    })

    messages = manager.get_messages()
    messages[0]["content"] = "Modified"

    assert manager.messages[0]["content"] == "Hello"


def test_add_message_stores_independent_copy():
    manager = ContextManager()

    message = {
        "role": "user",
        "content": "Hello",
    }

    manager.add_message(message)
    message["content"] = "Modified"

    assert manager.messages[0]["content"] == "Hello"


def test_estimate_tokens_returns_positive_value():
    manager = ContextManager()

    manager.add_message({
        "role": "user",
        "content": "Hello",
    })

    assert manager.estimate_tokens() > 0


def test_empty_context_has_zero_estimated_tokens():
    manager = ContextManager()

    assert manager.estimate_tokens() == 0


def test_remaining_tokens_calculates_correctly():
    manager = ContextManager(
        max_context_tokens=100,
        chars_per_token=4,
    )

    manager.add_message({
        "role": "user",
        "content": "Hello",
    })

    expected = 100 - manager.estimate_tokens()

    assert manager.remaining_tokens() == expected


def test_remaining_tokens_never_returns_negative():
    manager = ContextManager(
        max_context_tokens=1,
        chars_per_token=1,
    )

    manager.add_message({
        "role": "user",
        "content": "A long message that exceeds the budget.",
    })

    assert manager.remaining_tokens() == 0


def test_context_is_within_budget():
    manager = ContextManager(max_context_tokens=1000)

    manager.add_message({
        "role": "user",
        "content": "Hello",
    })

    assert manager.is_within_budget() is True


def test_context_exceeds_budget():
    manager = ContextManager(
        max_context_tokens=1,
        chars_per_token=1,
    )

    manager.add_message({
        "role": "user",
        "content": "This message exceeds the budget.",
    })

    assert manager.is_within_budget() is False


def test_add_message_rejects_unsupported_role():
    manager = ContextManager()

    with pytest.raises(ValueError, match="unsupported role"):
        manager.add_message({
            "role": "developer",
            "content": "Hello",
        })


def test_add_message_rejects_missing_user_content():
    manager = ContextManager()

    with pytest.raises(ValueError, match="content must be a string"):
        manager.add_message({"role": "user"})


def test_add_message_accepts_assistant_tool_calls():
    manager = ContextManager()

    manager.add_message({
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_123",
                "type": "function",
                "function": {
                    "name": "calculator",
                    "arguments": '{"expression": "5 + 5"}',
                },
            }
        ],
    })

    assert len(manager.messages) == 1


def test_add_message_rejects_assistant_without_content_or_tool_calls():
    manager = ContextManager()

    with pytest.raises(ValueError, match="require content or tool calls"):
        manager.add_message({
            "role": "assistant",
            "content": None,
        })


def test_add_message_accepts_tool_result():
    manager = ContextManager()

    manager.add_message({
        "role": "tool",
        "tool_call_id": "call_123",
        "content": '{"success": true, "result": 10}',
    })

    assert len(manager.messages) == 1


def test_add_message_rejects_tool_message_without_call_id():
    manager = ContextManager()

    with pytest.raises(ValueError, match="tool_call_id"):
        manager.add_message({
            "role": "tool",
            "content": "10",
        })
