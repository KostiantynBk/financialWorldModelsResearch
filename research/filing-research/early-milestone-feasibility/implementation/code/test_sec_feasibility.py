"""Offline tests on INVENTED fixtures only (fake CIKs/accessions; no real issuer, no network)."""
import datetime as dt
import json
import os
import tempfile
import unittest

import sec_feasibility as s


def hit(adsh, cik, date, form="8-K", fname="d1.htm", ftype="8-K"):
    return {"_id": f"{adsh}:{fname}", "_source": {"ciks": [cik], "form": form, "file_date": date,
                                                  "file_type": ftype, "display_names": ["SECRET CURRENT NAME (TKR)"],
                                                  "sics": ["9999"], "root_forms": [form.split("/")[0]]}}


def resp(hits, total=None, relation="eq"):
    return {"hits": {"total": {"value": len(hits) if total is None else total, "relation": relation}, "hits": hits}}


class TestQueries(unittest.TestCase):
    def test_params_mirror_ui(self):
        p = s.fts_params("first commercial lot", dt.date(2016, 1, 1), dt.date(2016, 12, 31))
        self.assertEqual(p["q"], '"first commercial lot"')
        self.assertEqual(p["forms"], "8-K,10-Q,10-K")
        self.assertEqual((p["dateRange"], p["category"]), ("custom", "custom"))
        self.assertNotIn("from", p)
        p3 = s.fts_params("first batch", dt.date(2016, 1, 1), dt.date(2016, 1, 31), page_index=2)
        self.assertEqual((p3["page"], p3["from"]), ("3", "200"))
        self.assertIn("q=%22first%20batch%22", s.fts_url(p3))

    def test_window_clipping(self):
        self.assertEqual(s.segment_bounds(2025), (dt.date(2025, 1, 1), dt.date(2025, 11, 30)))
        self.assertEqual(s.segment_bounds(2016, 2), (dt.date(2016, 2, 1), dt.date(2016, 2, 29)))
        self.assertEqual(s.segment_bounds(2024, 12), (dt.date(2024, 12, 1), dt.date(2024, 12, 31)))
        self.assertEqual(s.year_months(2025)[-1], 11)
        self.assertEqual(len(s.PHRASES), 17)

    def test_reject_quote(self):
        with self.assertRaises(ValueError):
            s.fts_params('a"b', dt.date(2016, 1, 1), dt.date(2016, 1, 2))


class TestParse(unittest.TestCase):
    def test_drops_current_fields(self):
        total, rel, hs = s.parse_fts(resp([hit("0000000001-16-000001", "0000000001", "2016-03-01")]))
        self.assertEqual((total, rel), (1, "eq"))
        self.assertNotIn("display_names", hs[0])
        self.assertNotIn("sics", hs[0])
        self.assertEqual(hs[0]["adsh"], "0000000001-16-000001")

    def test_schema_errors(self):
        for bad in ({}, {"error": "Blank search not valid."}, {"hits": {"hits": []}},
                    resp([{"_id": "nocolon", "_source": {}}]),
                    resp([{"_id": "0000000001-16-000001:x.htm", "_source": {"ciks": [], "form": "8-K", "file_date": "2016-01-02"}}])):
            with self.assertRaises(s.SchemaError):
                s.parse_fts(bad)

    def test_split_rule(self):
        self.assertTrue(s.needs_split(10000, "eq"))
        self.assertTrue(s.needs_split(50, "gte"))
        self.assertFalse(s.needs_split(9999, "eq"))
        self.assertEqual(s.pages_needed(0), 1)
        self.assertEqual(s.pages_needed(201), 3)


class TestDedupOrder(unittest.TestCase):
    def setUp(self):
        raw = [
            (2, "first batch", hit("0000000005-16-000009", "0000000005", "2016-05-01")),
            (1, "first commercial lot", hit("0000000005-16-000009", "0000000005", "2016-05-01", fname="ex99.htm", ftype="EX-99.1")),
            (1, "first commercial lot", hit("0000000003-16-000002", "0000000030", "2016-02-01")),
            (1, "first commercial lot", hit("0000000002-16-000003", "0000000002", "2016-02-01")),
            (1, "first commercial batch", hit("0000000004-17-000001", "0000000004", "2017-01-05", form="10-Q")),
            (1, "first commercial batch", hit("0000000004-17-000002", "0000000004", "2017-01-05", form="10-K/A")),
            (1, "first commercial batch", hit("0000000006-15-000001", "0000000006", "2015-12-31")),
            (2, "first batch", hit("0000000007-18-000001", "0000000007", "2018-07-07")),
            (1, "first commercial batch", hit("0000000008-25-000001", "0000000008", "2025-12-01")),
        ]
        tagged = []
        for tier, phrase, h in raw:
            _, _, hs = s.parse_fts(resp([h]))
            tagged.append((tier, phrase, hs[0]))
        self.acc, self.drops = s.build_accessions(tagged)

    def test_dedup_tier_and_docs(self):
        a = self.acc["0000000005-16-000009"]
        self.assertEqual(a.tier, 1)  # earliest tier wins
        self.assertEqual(len(a.docs), 2)  # parent doc + exhibit, one accession
        reasons = sorted(d["reason"] for d in self.drops)
        self.assertEqual(reasons, ["FORM_OUT_OF_SCOPE", "HIT_OUT_OF_WINDOW", "HIT_OUT_OF_WINDOW"])

    def test_round_robin(self):
        q = s.round_robin_queue(self.acc, {1: set(s.YEARS), 2: set(s.YEARS)})
        order = [a.adsh for a in q]
        # tier 1: 2016 first item (date asc, then CIK numeric: 2 before 30), 2017, then 2016 again...
        self.assertEqual(order, ["0000000002-16-000003", "0000000004-17-000001", "0000000003-16-000002",
                                 "0000000005-16-000009", "0000000007-18-000001"])

    def test_incomplete_year_excluded(self):
        q = s.round_robin_queue(self.acc, {1: {2017}, 2: set()})
        self.assertEqual([a.adsh for a in q], ["0000000004-17-000001"])


class TestClock(unittest.TestCase):
    def test_dst(self):
        self.assertEqual(s.et_offset_hours(dt.datetime(2016, 3, 13, 1, 59)), -5)
        self.assertEqual(s.et_offset_hours(dt.datetime(2016, 3, 13, 3, 0)), -4)
        self.assertEqual(s.et_offset_hours(dt.datetime(2016, 11, 6, 0, 30)), -4)
        self.assertEqual(s.et_offset_hours(dt.datetime(2016, 11, 6, 2, 30)), -5)

    def test_cutoff_late_acceptance(self):
        c = s.decision_cutoff("2019-07-02", "2019-07-01 18:05:00")
        self.assertEqual(c["cutoff_date_et"], "2019-07-02")
        self.assertEqual(c["cutoff_utc"], "2019-07-03T03:59:59Z")
        c2 = s.decision_cutoff("2020-01-10", None)
        self.assertEqual(c2["cutoff_utc"], "2020-01-11T04:59:59Z")
        self.assertIn("acceptance unknown", c2["basis"])

    def test_index_page(self):
        html = ('<div class="infoHead">Filing Date</div>\n<div class="info">2018-04-03</div>'
                '<div class="infoHead">Accepted</div>\n<div class="info">2018-04-03 16:31:02</div>')
        self.assertEqual(s.parse_index_page(html), {"filing_date": "2018-04-03", "accepted_et": "2018-04-03 16:31:02"})
        with self.assertRaises(s.SchemaError):
            s.parse_index_page("<html>nothing</html>")

    def test_then_known(self):
        self.assertTrue(s.then_known("2018-04-03", "2018-04-03T16:31:02.000Z", "2018-04-03"))
        self.assertFalse(s.then_known("2018-04-04", None, "2018-04-03"))
        self.assertFalse(s.then_known("2018-04-03", "2018-04-04T00:10:00.000Z", "2018-04-03"))
        self.assertFalse(s.then_known("2018-04-03", None, "2018-04-03"))
        self.assertTrue(s.then_known("2018-04-02", None, "2018-04-03"))


class TestSubmissions(unittest.TestCase):
    def test_filter_drops_future(self):
        sub = {"name": "SECRET CURRENT NAME", "tickers": ["TKR"], "exchanges": ["Nasdaq"],
               "filings": {"recent": {
                   "accessionNumber": ["0000000001-19-000003", "0000000001-18-000002", "0000000001-18-000001"],
                   "filingDate": ["2019-01-05", "2018-06-01", "2018-01-02"],
                   "acceptanceDateTime": ["2019-01-05T10:00:00.000Z", "2018-06-01T17:00:00.000Z", "2018-01-02T09:00:00.000Z"],
                   "form": ["25-NSE", "10-Q", "10-K"], "primaryDocument": ["x.xml", "q.htm", "k.htm"]},
                   "files": [{"name": "CIK0000000001-submissions-001.json", "filingFrom": "2005-01-01"},
                             {"name": "CIK0000000001-submissions-002.json", "filingFrom": "2019-02-01"}]}}
        rows = s.filter_submissions(sub, "2018-06-01")
        self.assertEqual([r["form"] for r in rows], ["10-Q", "10-K"])
        self.assertNotIn("SECRET", json.dumps(rows))
        self.assertEqual(s.submissions_extra_files(sub, "2018-06-01"), ["CIK0000000001-submissions-001.json"])

    def test_schema(self):
        with self.assertRaises(s.SchemaError):
            s.filter_submissions({"filings": {"recent": {"accessionNumber": ["a"]}}}, "2018-01-01")
        with self.assertRaises(s.SchemaError):
            s.filter_submissions({}, "2018-01-01")


class TestPacket(unittest.TestCase):
    def good(self):
        return {"packet_id": "P01", "cutoff": s.decision_cutoff("2018-04-03", "2018-04-03 16:31:02"),
                "evidence": [{"evidence_id": "E1", "cik": "0000000001", "accession": "0000000001-18-000004",
                              "url": "https://www.sec.gov/Archives/edgar/data/1/000000000118000004/ex99.htm",
                              "filing_date": "2018-04-03", "acceptance_et": "2018-04-03 16:31:02",
                              "locator": "EX-99.1 para 2", "excerpt": "[ISSUER] completed its first batch."}]}

    def test_valid(self):
        self.assertEqual(s.validate_packet(self.good(), ["Acme Widgets", "AWX"]), [])

    def test_violations(self):
        p = self.good()
        p["evidence"][0]["filing_date"] = "2018-04-04"
        p["eligibility"] = "eligible"
        p["evidence"][0]["excerpt"] = "AWX " + "w " * 200
        p["evidence"][0]["url"] = "https://www.sec.gov/Archives/edgar/data/2/000000000118000004/ex99.htm"
        errs = " | ".join(s.validate_packet(p, ["AWX"]))
        for frag in ("forbidden key", "not public by cutoff", "words", "mismatch", "unredacted"):
            self.assertIn(frag, errs)

    def test_blind_order_deterministic(self):
        a = s.packet_order(["C01", "C02", "C03", "K01"], "ab" * 32)
        self.assertEqual(a, s.packet_order(["K01", "C03", "C02", "C01"], "ab" * 32))
        self.assertEqual(sorted(a), ["C01", "C02", "C03", "K01"])


class TestReleaseGate(unittest.TestCase):
    def test_refuses_without_release_or_ua(self):
        with tempfile.TemporaryDirectory() as d:
            spec = os.path.join(d, "spec.md")
            with open(spec, "w") as f:
                f.write("spec")
            rel = os.path.join(d, "rel.json")
            with self.assertRaises(s.ReleaseError):
                s.Client(spec, rel, os.path.join(d, "ledger.csv"))
            with open(rel, "w") as f:
                json.dump({"release": "QUERY_RELEASE", "spec_sha256": "0" * 64}, f)
            with self.assertRaises(s.ReleaseError):
                s.Client(spec, rel, os.path.join(d, "ledger.csv"))
            with open(rel, "w") as f:
                json.dump({"release": "QUERY_RELEASE", "spec_sha256": s.sha256_file(spec)}, f)
            old = os.environ.pop("SEC_USER_AGENT", None)
            try:
                with self.assertRaises(s.ReleaseError):
                    s.Client(spec, rel, os.path.join(d, "ledger.csv"))
                os.environ["SEC_USER_AGENT"] = "Research Client test@example.invalid"
                c = s.Client(spec, rel, os.path.join(d, "ledger.csv"))
                with self.assertRaises(s.AccessBlocked):
                    c.get("https://example.com/x", "fts_discovery")  # host allow-list, no request made
                c.total = s.HARD_TOTAL
                with self.assertRaises(s.BudgetExhausted):
                    c.get("https://efts.sec.gov/LATEST/search-index?q=x", "fts_discovery")
            finally:
                os.environ.pop("SEC_USER_AGENT", None)
                if old is not None:
                    os.environ["SEC_USER_AGENT"] = old


if __name__ == "__main__":
    unittest.main(verbosity=1)
