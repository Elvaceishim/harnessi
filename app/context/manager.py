
import json
from copy import deepcopy
from math import ceil
from typing import Any


class ContextManager:
    """Manage conversation messages and estimate context usage."""

    def __init__(
        self,
        max_context_tokens: int = 8000,
        chars_per_token: int = 4,
    ):
        if (
            not isinstance(max_context_tokens, int)
            or isinstance(max_context_tokens, bool)
            or max_context_tokens <= 0
        ):
            raise ValueError("Context budget must be a positive integer.")

        if (
            not isinstance(chars_per_token, int)
            or isinstance(chars_per_token, bool)
            or chars_per_token <= 0
        ):
            raise ValueError("Characters per token must be a positive integer.")

        self.max_context_tokens = max_context_tokens
        self.chars_per_token = chars_per_token
        self.messages: list[dict[str, Any]] = []

    
    def _validate_message(self, message: dict[str, Any]) -> None:
        """Validate the structure of a conversation message."""

        if not isinstance(message, dict):
            raise ValueError("Message must be a dictionary.")

        role = message.get("role")

        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Message has an unsupported role.")

        if role in {"system", "user"}:
            if not isinstance(message.get("content"), str):
                raise ValueError("Message content must be a string.")

        elif role == "assistant":
            content = message.get("content")
            tool_calls = message.get("tool_calls")

            if content is not None and not isinstance(content, str):
                raise ValueError("Assistant content must be a string or None.")

            if tool_calls is not None and not isinstance(tool_calls, list):
                raise ValueError("Assistant tool_calls must be a list.")

            if content is None and not tool_calls:
                raise ValueError(
                    "Assistant messages require content or tool calls."
                )

        elif role == "tool":
            if not isinstance(message.get("tool_call_id"), str):
                raise ValueError("Tool messages require a tool_call_id.")

            if not isinstance(message.get("content"), str):
                raise ValueError("Tool message content must be a string.")

    def add_message(self, message: dict[str, Any]) -> None:
        """Validate and add a message to the conversation context."""

        self._validate_message(message)
        self.messages.append(deepcopy(message))


    def get_messages(self) -> list[dict[str, Any]]:
        """Return a copy of the conversation messages."""

        return deepcopy(self.messages)

    def estimate_tokens(self) -> int:
        """Estimate token usage across the current messages."""

        total_tokens = 0

        for message in self.messages:
            serialized_message = json.dumps(
                message,
                ensure_ascii=False,
            )

            content_tokens = ceil(
                len(serialized_message) / self.chars_per_token
            )

            total_tokens += content_tokens + 4

        return total_tokens

    def remaining_tokens(self) -> int:
        """Return the estimated remaining context budget."""

        return max(
            0,
            self.max_context_tokens - self.estimate_tokens(),
        )

    def is_within_budget(self) -> bool:
        """Check whether the estimated context fits the configured budget."""

        return self.estimate_tokens() <= self.max_context_tokens
