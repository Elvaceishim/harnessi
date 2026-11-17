
import time
from typing import Callable, Any

from app.harness.error_handler import classify_error


MAX_RETRY_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 1


def execute_with_retry(
    function: Callable,
    arguments: dict,
    retry_safe: bool = False,
    on_retry: Callable | None = None,
) -> dict:
    """Execute a tool with bounded retries for transient errors."""

    attempts = 0

    while attempts < MAX_RETRY_ATTEMPTS:
        attempts += 1

        try:
            result = function(**arguments)

            return {
                "success": True,
                "result": result,
                "attempts": attempts,
            }

        except Exception as exc:
            classification = classify_error(exc)

            should_retry = (
                retry_safe
                and classification["retry_allowed"]
                and attempts < MAX_RETRY_ATTEMPTS
            )

            if should_retry:
                if on_retry:
                    on_retry(
                        attempt=attempts,
                        error_type=classification["error_type"],
                    )

                time.sleep(RETRY_DELAY_SECONDS)
                continue

            return {
                "success": False,
                "error": (
                    "Tool execution failed due to an internal error."
                    if classification["error_type"] == "internal"
                    else str(exc)
                ),
                "attempts": attempts,
                **classification,
            }
