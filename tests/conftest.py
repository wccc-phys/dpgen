"""Shared fixtures of the test suite.

The screening reports its details to scout.log in the working directory
($SCOUT_LOG); the tests keep them out of every file.
"""

import pytest


@pytest.fixture(autouse=True)
def _scout_details_in_no_file(monkeypatch):
    monkeypatch.setenv("SCOUT_LOG", "none")
