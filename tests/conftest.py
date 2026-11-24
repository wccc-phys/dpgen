"""Shared fixtures of the test suite.

The screening reports its details to scout.log in the working directory
($SCOUT_LOG); the tests keep them out of every file.
"""

import sys

import pytest


@pytest.fixture(autouse=True)
def _scout_details_in_no_file(monkeypatch):
    monkeypatch.setenv("SCOUT_LOG", "none")


@pytest.fixture(autouse=True)
def _no_exploration_task_carried_over_between_tests():
    """exploration_task() caches by the path it was given, which in the tests
    is relative to a working directory that changes from test to test: what
    one test read must not be served to the next."""
    module = sys.modules.get("dpgen.generator.lib.scout_select")
    if module is not None:
        module.exploration_task.cache_clear()
    yield
    if module is not None:
        module.exploration_task.cache_clear()
