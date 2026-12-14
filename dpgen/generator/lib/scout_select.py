"""Compatibility facade for the SCOUT screening engine.

The implementation lives in the ``scout`` package (``scout.screening``); DP-GEN
calls that package directly.  This module keeps the historical import path
``dpgen.generator.lib.scout_select`` working for callers and tests written
before the move.
"""

from scout import screening as _screening

__all__ = list(_screening.__all__)
globals().update(
    {name: value for name, value in vars(_screening).items() if not name.startswith("__")}
)
