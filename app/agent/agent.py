
import json

from app.agent.llm import generate_completion
from app.harness.tool_manager import ToolManager
from app.tools.calculator import evaluate_expression
from app.tools.schemas import CALCULATOR_TOOL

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

    manager.register_tool("calculator", evaluate_expression)
    manager.grant_permission("calculator")

    return manager


def run_agent(task: str) -> str:
    """Execute a task, using tools when the LLM requests them."""

    if not task.strip():
        raise ValueError("Task cannot be empty.")

    tool_manager = create_tool_manager()

    messages = [
        {
            "role": "user",
            "content": task,
        }
    ]

    # Ask the LLM to respond or request a tool.
    response = generate_completion(
        messages=messages,
        tools=[CALCULATOR_TOOL],
    )

    # No tool requested. Return the model's response.
    if not response.tool_calls:
        return response.content or ""

    # Preserve the assistant's tool-call request in conversation history.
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

    # Execute each requested tool through the ToolManager.
    if len(response.tool_calls) > MAX_TOOL_CALLS_PER_TASK:
        raise RuntimeError("Maximum tool-call limit exceeded.")

    for call in response.tool_calls:
        tool_name = call.function.name

        arguments = validate_tool_arguments(
            tool_name=tool_name,
            raw_arguments=call.function.arguments,
        )

        result = tool_manager.execute(
            name=tool_name,
            arguments=arguments,
        )

        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            }
        )

    # Give the tool results back to the LLM for its final response.
    final_response = generate_completion(messages=messages)

    return final_response.content or ""
