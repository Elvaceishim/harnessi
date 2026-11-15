
import pytest

from app.tools.calculator import evaluate_expression


def test_addition():
    assert evaluate_expression("10 + 5") == 15


def test_subtraction():
    assert evaluate_expression("20 - 8") == 12


def test_multiplication():
    assert evaluate_expression("245 * 18") == 4410


def test_division():
    assert evaluate_expression("20 / 4") == 5


def test_parentheses():
    assert evaluate_expression("(10 + 5) * 2") == 30


def test_rejects_unsupported_operations():
    with pytest.raises(ValueError):
        evaluate_expression("2 ** 5")


def test_rejects_python_code():
    with pytest.raises(ValueError):
        evaluate_expression("__import__('os').system('ls')")


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        evaluate_expression("10 / 0")
