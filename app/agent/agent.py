
import json

from app.agent.llm import generate_completion
from app.harness.tool_manager import ToolManager
from app.tools.calculator import evaluate_expression
from app.tools.schemas import CALCULATOR_TOOL
from app.harness.error_handler import classify_error
from app.harness.retry_handler import execute_with_retry
from time import perf_counter
from app.observability.logger import ExecutionLogger
from app.context.manager import ContextManager
from typing import Callable


MAX_TOOL_CALLS_PER_TASK = 3


def validate_tool_arguments(
    tool_name: str,
    raw_arguments: str,
) -> dict:
    """Validate tool names and arguments before execution."""

    if tool_name != "calculator":
        raise ValueError(f"Unsupported tool: '{tool_name}'.")

    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise ValueError("Tool arguments must contain valid JSON.") from exc

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    if set(arguments.keys()) != {"expression"}:
        raise ValueError("Calculator requires exactly one argument: expression.")

    expression = arguments["expression"]

    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Calculator expression must be a non-empty string.")

    return arguments


def create_tool_manager() -> ToolManager:
    """Register tools and configure their permissions."""

    manager = ToolManager()

    manager.register_tool(
        "calculator",
        evaluate_expression,
        retry_safe=True,
        isolated=True,
        timeout_seconds=5,
    )
    manager.grant_permission("calculator")

    return manager


def execute_tool(
    tool_manager: ToolManager,
    tool_name: str,
    arguments: dict,
    logger: ExecutionLogger | None = None,
) -> dict:
    """Execute an authorised tool with bounded retries."""

    try:
        if tool_name not in tool_manager.tools:
            raise ValueError(f"Tool '{tool_name}' is not registered.")

        if tool_name not in tool_manager.allowed_tools:
            raise PermissionError(
                f"Permission denied for tool '{tool_name}'."
            )

        def execute_registered_tool(**tool_arguments):
            return tool_manager.execute(
                name=tool_name,
                arguments=tool_arguments,
            )

        def log_retry(attempt: int, error_type: str) -> None:
            if logger:
                logger.log_event(
                    "tool_retry",
                    {
                        "tool_name": tool_name,
                        "attempt": attempt,
                        "error_type": error_type,
                    },
                )

        return execute_with_retry(
            function=execute_registered_tool,
            arguments=arguments,
            retry_safe=tool_manager.is_retry_safe(tool_name),
            on_retry=log_retry,
        )

    except Exception as exc:
        classification = classify_error(exc)

        error_message = (
            "Tool execution failed due to an internal error."
            if classification["error_type"] == "internal"
            else str(exc)
        )

        return {
            "success": False,
            "error": error_message,
            "attempts": 0,
            **classification,
        }


def run_agent(
    task: str,
    logger: ExecutionLogger | None = None,
    approval_callback: Callable[[str, dict], bool] | None = None,
) -> str:
    """Execute a task with managed context and optional tool approval."""

    if not task.strip():
        raise ValueError("Task cannot be empty.")

    execution_logger = logger or ExecutionLogger()
    start_time = perf_counter()
    total_tool_calls = 0

    execution_logger.log_event(
        "execution_started",
        {"task_length": len(task)},
    )

    try:
        tool_manager = create_tool_manager()
        context_manager = ContextManager()

        context_manager.add_message({
            "role": "user",
            "content": task,
        })

        while True:
            if not context_manager.is_within_budget():
                execution_logger.log_event(
                    "execution_failed",
                    {
                        "reason": "context_budget_exceeded",
                        "tool_calls": total_tool_calls,
                        "duration_seconds": perf_counter() - start_time,
                    },
                )
                return (
                    "I couldn't complete the task because "
                    "the context budget was exceeded."
                )

            response = generate_completion(
                messages=context_manager.get_messages(),
                tools=[CALCULATOR_TOOL],
            )

            if not response.tool_calls:
                result = response.content or ""

                context_manager.add_message({
                    "role": "assistant",
                    "content": result,
                })

                execution_logger.log_event(
                    "execution_completed",
                    {
                        "status": "completed",
                        "tool_calls": total_tool_calls,
                        "duration_seconds": perf_counter() - start_time,
                    },
                )
                return result

            context_manager.add_message({
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in response.tool_calls
                ],
            })

            for call in response.tool_calls:
                if total_tool_calls >= MAX_TOOL_CALLS_PER_TASK:
                    execution_logger.log_event(
                        "execution_failed",
                        {
                            "reason": "tool_execution_budget_exceeded",
                            "tool_calls": total_tool_calls,
                            "duration_seconds": perf_counter() - start_time,
                        },
                    )
                    return (
                        "I couldn't complete the task because "
                        "the maximum tool execution budget was exceeded."
                    )

                total_tool_calls += 1
                tool_name = call.function.name

                execution_logger.log_event(
                    "tool_called",
                    {
                        "tool_name": tool_name,
                        "tool_call_id": call.id,
                    },
                )

                try:
                    arguments = validate_tool_arguments(
                        tool_name=tool_name,
                        raw_arguments=call.function.arguments,
                    )

                    if approval_callback is not None:
                        approved = approval_callback(tool_name, arguments)
                    else:
                        approved = True

                    if not approved:
                        tool_result = {
                            "success": False,
                            "error": (
                                "Tool execution was rejected by the "
                                "approval callback."
                            ),
                            "recoverable": False,
                            "error_type": "approval_rejected",
                            "attempts": 0,
                        }

                        execution_logger.log_event(
                            "tool_approval_rejected",
                            {
                                "tool_name": tool_name,
                                "tool_call_id": call.id,
                            },
                        )
                    else:
                        tool_result = execute_tool(
                            tool_manager=tool_manager,
                            tool_name=tool_name,
                            arguments=arguments,
                            logger=execution_logger,
                        )

                except (ValueError, PermissionError) as exc:
                    tool_result = {
                        "success": False,
                        "error": str(exc),
                        "recoverable": False,
                    }

                if tool_result["success"]:
                    execution_logger.log_event(
                        "tool_succeeded",
                        {
                            "tool_name": tool_name,
                            "attempts": tool_result.get("attempts", 0),
                        },
                    )
                else:
                    execution_logger.log_event(
                        "tool_failed",
                        {
                            "tool_name": tool_name,
                            "error_type": tool_result.get(
                                "error_type",
                                "validation",
                            ),
                            "attempts": tool_result.get("attempts", 0),
                        },
                    )

                context_manager.add_message({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(tool_result),
                })

    except Exception:
        execution_logger.log_event(
            "execution_failed",
            {
                "reason": "unexpected_execution_error",
                "tool_calls": total_tool_calls,
                "duration_seconds": perf_counter() - start_time,
            },
        )
        raise

