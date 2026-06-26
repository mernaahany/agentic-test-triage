"""
Tests for the simple app.

test_add_fail is INTENTIONALLY broken to trigger the triage workflow
in CI. This is for demo/hackathon purposes.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from app import add, subtract, multiply


def test_add_pass():
    assert add(2, 3) == 5


def test_add_fail():
    # INTENTIONAL FAILURE FOR DEMO
    # This should be 4, not 5 — triggers the triage workflow
    assert add(2, 2) == 5


def test_subtract_pass():
    assert subtract(10, 4) == 6


def test_multiply_pass():
    assert multiply(3, 7) == 21