
def classify_error(error: Exception) -> dict:
    """Classify an execution error and determine whether retry is allowed."""

    if isinstance(error, (TimeoutError, ConnectionError)):
        return {
            "error_type": "transient",
            "recoverable": True,
            "retry_allowed": True,
        }

    if isinstance(error, PermissionError):
        return {
            "error_type": "permission",
            "recoverable": False,
            "retry_allowed": False,
        }

    if isinstance(error, ValueError):
        return {
            "error_type": "validation",
            "recoverable": False,
            "retry_allowed": False,
        }

    return {
        "error_type": "internal",
        "recoverable": False,
        "retry_allowed": False,
    }
