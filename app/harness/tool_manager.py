from multiprocessing import get_context
from multiprocessing.connection import Connection
from typing import Callable, Any


def _run_tool_in_process(
    connection: Connection,
    function: Callable,
    arguments: dict[str, Any],
) -> None:
    """Run a tool in a child process and return its result or error."""

    try:
        result = function(**arguments)
        connection.send(("success", result))
    except Exception as exc:
        try:
            connection.send(("error", exc))
        except Exception:
            connection.send((
                "error",
                RuntimeError("The isolated tool failed."),
            ))
    finally:
        connection.close()


class ToolManager:
    def __init__(self):
        self.tools: dict[str, Callable] = {}
        self.allowed_tools: set[str] = set()
        self.retry_safe_tools: set[str] = set()
        self.isolated_tools: dict[str, float] = {}

    def register_tool(
        self,
        name: str,
        function: Callable,
        retry_safe: bool = False,
        isolated: bool = False,
        timeout_seconds: float = 5,
    ) -> None:
        if isolated and timeout_seconds <= 0:
            raise ValueError("Tool timeout must be greater than zero.")
        if name in self.tools:
            raise ValueError(f"Tool '{name}' is already registered.")

        self.tools[name] = function

        if isolated:
            self.isolated_tools[name] = timeout_seconds

        if retry_safe:
            self.retry_safe_tools.add(name)

        if isolated:
            if timeout_seconds <= 0:
                raise ValueError("Tool timeout must be greater than zero.")

            self.isolated_tools[name] = timeout_seconds

    def grant_permission(self, name: str) -> None:
        if name not in self.tools:
            raise ValueError(f"Tool '{name}' is not registered.")

        self.allowed_tools.add(name)

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> Any:
        if name not in self.tools:
            raise ValueError(f"Tool '{name}' is not registered.")

        if name not in self.allowed_tools:
            raise PermissionError(
                f"Permission denied for tool '{name}'."
            )

        function = self.tools[name]

        if name not in self.isolated_tools:
            return function(**arguments)

        timeout_seconds = self.isolated_tools[name]
        context = get_context("spawn")
        parent_connection, child_connection = context.Pipe()

        process = context.Process(
            target=_run_tool_in_process,
            args=(child_connection, function, arguments),
        )

        process.start()
        child_connection.close()

        try:
            if not parent_connection.poll(timeout_seconds):
                process.terminate()
                process.join()
                raise TimeoutError(
                    f"Tool '{name}' exceeded its "
                    f"{timeout_seconds}-second timeout."
                )

            status, payload = parent_connection.recv()

            if status == "error":
                raise payload

            return payload

        finally:
            parent_connection.close()

            if process.is_alive():
                process.join(timeout=0.1)

            if process.is_alive():
                process.terminate()
                process.join()

    def is_retry_safe(self, name: str) -> bool:
        """Check whether a registered tool is safe to retry."""

        return name in self.retry_safe_tools