
from typing import Callable, Any


class ToolManager:
    def __init__(self):
        self.tools: dict[str, Callable] = {}
        self.allowed_tools: set[str] = set()

    def register_tool(
        self,
        name: str,
        function: Callable,
    ) -> None:
        if name in self.tools:
            raise ValueError(f"Tool '{name}' is already registered.")

        self.tools[name] = function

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

        return self.tools[name](**arguments)
