
import json

from app.agent.llm import generate_completion
from app.harness.tool_manager import ToolManager
from app.tools.calculator import evaluate_expression
from app.tools.schemas import CALCULATOR_TOOL
from app.harness.error_handler import classify_error
from app.harness.retry_handler import execute_with_retry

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
    )
    manager.grant_permission("calculator")

    return manager


def execute_tool(
    tool_manager: ToolManager,
    tool_name: str,
    arguments: dict,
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

        return execute_with_retry(
            function=execute_registered_tool,
            arguments=arguments,
            retry_safe=tool_manager.is_retry_safe(tool_name),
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

def run_agent(task: str) -> str:
    """Execute a task with bounded, multi-round tool calling."""

    if not task.strip():
        raise ValueError("Task cannot be empty.")

    tool_manager = create_tool_manager()

    messages = [
        {
            "role": "user",
            "content": task,
        }
    ]

    total_tool_calls = 0

    while True:
        response = generate_completion(
            messages=messages,
            tools=[CALCULATOR_TOOL],
        )

        # The LLM has completed the task.
        if not response.tool_calls:
            return response.content or ""

        # Preserve the assistant's tool-call request.
        messages.append(
            {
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
            }
        )

        for call in response.tool_calls:

            # Enforce a total execution budget.
            if total_tool_calls >= MAX_TOOL_CALLS_PER_TASK:
                return (
                    "I couldn't complete the task because "
                    "the maximum tool execution budget was exceeded."
                )

            total_tool_calls += 1

            tool_name = call.function.name

            try:
                arguments = validate_tool_arguments(
                    tool_name=tool_name,
                    raw_arguments=call.function.arguments,
                )

                result = execute_tool(
                    tool_manager=tool_manager,
                    tool_name=tool_name,
                    arguments=arguments,
                )

            except (ValueError, PermissionError) as exc:
                result = {
                    "success": False,
                    "error": str(exc),
                    "recoverable": False,
                }

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                }
            )
