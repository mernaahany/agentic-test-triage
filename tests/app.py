"""
Simple app under test.

This exists solely to give CI something to run and fail on.
In a real project, this would be your actual application code.
"""


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def subtract(a: int, b: int) -> int:
    """Subtract b from a."""
    return a - b


def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b