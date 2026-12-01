"""Fail-closed error types. The ledger raises instead of doing an impossible or unknowable thing."""


class LedgerError(Exception):
    """An operation the ledger refuses to perform (e.g. a fill that would need data it does not have)."""


class InputError(LedgerError):
    """Invalid, inconsistent, unsupported or non-synthetic input."""


class LookAheadError(LedgerError):
    """A decision-time view was asked for information that is not yet known."""
