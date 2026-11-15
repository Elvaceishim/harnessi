
from app.agent.llm import generate_response


def run_agent(task: str) -> str:
    """Execute a task using the underlying LLM."""

    if not task.strip():
        raise ValueError("Task cannot be empty.")

    return generate_response(task)
