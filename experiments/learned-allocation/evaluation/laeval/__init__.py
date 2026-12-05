"""laeval — independent, deterministic, synthetic-only evaluator for learned-allocation books.

Private research tooling. Accepts only panels scoped ``synthetic-only``; it is not
validated for, and must not be pointed at, market data.
"""

from .actions import HOLD, Action, ActionError, parse_action
from .baselines import CashBook, ConstantTarget, EqualWeightBuyAndHold
from .panel import SCOPE, PanelError, SyntheticPanel, invented_panel
from .runner import BANNER, CONVENTION, FEE_RATE, INITIAL_CASH, DecisionContext, run_book, run_books

__all__ = ["HOLD", "Action", "ActionError", "parse_action", "CashBook", "ConstantTarget",
           "EqualWeightBuyAndHold", "SCOPE", "PanelError", "SyntheticPanel", "invented_panel",
           "BANNER", "CONVENTION", "FEE_RATE", "INITIAL_CASH", "DecisionContext", "run_book",
           "run_books"]
