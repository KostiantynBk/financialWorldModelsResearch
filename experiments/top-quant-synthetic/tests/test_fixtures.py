"""Every hand-checkable fixture value must match the ledger."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synthledger.fixtures import FIXTURES  # noqa: E402


class HandChecks(unittest.TestCase):
    def test_all_fixtures(self):
        for f in FIXTURES:
            for c in f():
                with self.subTest(fixture=c.fixture, check=c.label):
                    self.assertTrue(c.ok, f"hand {c.hand!r} != ledger {c.got!r}")


if __name__ == "__main__":
    unittest.main()
