import pytest

from sec_rag.core import safe_arithmetic


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2", 3),
        ("10 - 4 * 2", 2),
        ("(10 - 4) * 2", 12),
        ("2 ** 10", 1024),
        ("-5 + 3", -2),
        ("+7", 7),
        ("34550 / 416161", 34550 / 416161),
        ("1.5 * 4", 6.0),
    ],
)
def test_valid_expressions(expression: str, expected: float) -> None:
    assert safe_arithmetic(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd')",
        "[1, 2, 3]",
        "'a' * 3",
        "x + 1",
        "abs(-1)",
        "(lambda: 1)()",
        "1 if True else 2",
        "10 % 3",
        "10 // 3",
    ],
)
def test_rejects_anything_but_arithmetic(expression: str) -> None:
    with pytest.raises(ValueError):
        safe_arithmetic(expression)


def test_invalid_syntax_raises() -> None:
    with pytest.raises(SyntaxError):
        safe_arithmetic("1 +")


def test_division_by_zero_propagates() -> None:
    with pytest.raises(ZeroDivisionError):
        safe_arithmetic("1 / 0")


@pytest.mark.parametrize(
    "expression",
    [
        "9 ** 9 ** 9",
        "2 ** 100000",
        "(9 ** 99) ** 99 ** 2",
        "10 ** 1001",
        "1 + " * 100 + "1",
    ],
)
def test_rejects_resource_exhaustion(expression: str) -> None:
    with pytest.raises(ValueError):
        safe_arithmetic(expression)


def test_reasonable_powers_still_work() -> None:
    assert safe_arithmetic("2 ** 64") == 2**64
    assert safe_arithmetic("1.05 ** 10") == pytest.approx(1.05**10)
    assert safe_arithmetic("2 ** -2") == 0.25
