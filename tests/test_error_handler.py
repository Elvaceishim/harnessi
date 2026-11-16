from app.harness.error_handler import classify_error


def test_classifies_timeout_as_transient():
    result = classify_error(TimeoutError("Request timed out"))

    assert result == {
        "error_type": "transient",
        "recoverable": True,
        "retry_allowed": True,
    }


def test_classifies_connection_error_as_transient():
    result = classify_error(ConnectionError("Connection failed"))

    assert result["error_type"] == "transient"
    assert result["retry_allowed"] is True


def test_classifies_permission_error():
    result = classify_error(PermissionError("Access denied"))

    assert result["error_type"] == "permission"
    assert result["recoverable"] is False
    assert result["retry_allowed"] is False


def test_classifies_validation_error():
    result = classify_error(ValueError("Invalid input"))

    assert result["error_type"] == "validation"
    assert result["recoverable"] is False
    assert result["retry_allowed"] is False


def test_classifies_unexpected_error_as_internal():
    result = classify_error(RuntimeError("Unexpected failure"))

    assert result["error_type"] == "internal"
    assert result["recoverable"] is False
    assert result["retry_allowed"] is False