"""Whisper Lang AI primitives.

Pure-Python, IDE-independent helpers shared by the runtime, the CLI and the
LSP.  Modules here must never import the ``ide`` package.
"""

from .budget import Budget, BudgetExceeded, Usage, budget
from .eval_harness import evaluate as eval

__all__ = ["think_parser", "Budget", "BudgetExceeded", "Usage", "budget", "eval"]
