
CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": (
            "Perform basic arithmetic calculations. "
            "Use this tool when a task requires mathematical computation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "The arithmetic expression to evaluate, "
                        "for example: 245 * 18"
                    ),
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}
