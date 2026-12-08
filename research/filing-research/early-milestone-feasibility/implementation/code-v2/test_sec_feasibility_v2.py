"""Offline v2 tests on INVENTED fixtures only.  No socket is opened: Client.get is exercised with a fake opener."""
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import tempfile
import unittest
import urllib.error
import zlib
from email.message import Message

import sec_feasibility_v2 as s

SEG = {"tier": 1, "phrase": "first commercial lot", "start": "2016-01-01", "end": "2016-12-31"}


def row(adsh, fname="d1.htm", cik="1", date="2016-03-01", form="8-K", ftype="8-K"):
    return s.normalise_row({"adsh": adsh, "file_name": fname, "ciks": [cik], "file_date": date, "form": form, "file_type": ftype})


def page(k, rows, total, relation="eq", **over):
    req = {"q": '"first commercial lot"', "forms": "8-K,10-Q,10-K", "startdt": "2016-01-01", "enddt": "2016-12-31"}
    req.update(over)
    return {"page_index": k, "request": req, "total": total, "relation": relation, "rows": rows}


def acc_no(i):
    return f"0000000001-16-{i:06d}"


class TestRelationAndParse(unittest.TestCase):
    def test_missing_invalid_relation_not_exact(self):
        base = {"hits": {"total": {"value": 5}, "hits": []}}
        self.assertEqual(s.parse_fts(base)[1], "missing")
        base["hits"]["total"]["relation"] = "approx"
        self.assertEqual(s.parse_fts(base)[1], "invalid")
        for rel in ("missing", "invalid", "gte"):
            self.assertTrue(s.needs_split(5, rel))
        self.assertFalse(s.needs_split(5, "eq"))
        self.assertTrue(s.needs_split(10000, "eq"))

    def test_ui_row_without_accession_rejected(self):
        with self.assertRaises(s.SchemaError):
            s.normalise_row({"adsh": None, "file_name": "x.htm", "ciks": ["1"], "file_date": "2016-01-02", "form": "8-K"})
        with self.assertRaises(s.SchemaError):
            s.normalise_row({"adsh": acc_no(1), "file_name": "../x", "ciks": ["1"], "file_date": "2016-01-02", "form": "8-K"})


class TestSegment(unittest.TestCase):
    def full(self, total):
        rows = [row(acc_no(i)) for i in range(total)]
        return [page(k, rows[k * 100:(k + 1) * 100], total) for k in range(s.pages_needed(total))]

    def test_complete(self):
        r = s.verify_segment(SEG, self.full(250))
        self.assertEqual(r["status"], "COMPLETE", r["reasons"])
        self.assertEqual(s.verify_segment(SEG, [page(0, [], 0)])["status"], "COMPLETE")

    def test_duplicate_across_pages_not_silently_merged(self):
        pages = self.full(150)
        pages[1]["rows"][0] = pages[0]["rows"][0]
        r = s.verify_segment(SEG, pages)
        self.assertEqual(r["status"], "INCOMPLETE")
        self.assertTrue(any("duplicate" in x for x in r["reasons"]))

    def test_missing_page_wrong_scope_relation_date(self):
        pages = self.full(250)
        self.assertEqual(s.verify_segment(SEG, pages[:2])["status"], "INCOMPLETE")
        pages2 = self.full(50)
        pages2[0]["request"]["enddt"] = "2016-06-30"
        self.assertEqual(s.verify_segment(SEG, pages2)["status"], "INCOMPLETE")
        pages3 = self.full(50)
        pages3[0]["relation"] = "missing"
        self.assertEqual(s.verify_segment(SEG, pages3)["status"], "INCOMPLETE")
        pages4 = self.full(50)
        pages4[0]["rows"][3] = row(acc_no(999), date="2017-01-01")
        self.assertEqual(s.verify_segment(SEG, pages4)["status"], "INCOMPLETE")
        pages5 = self.full(150)
        pages5.append(page(1, pages5[1]["rows"], 150))  # same page enumerated twice
        self.assertEqual(s.verify_segment(SEG, pages5)["status"], "INCOMPLETE")


class TestRouting(unittest.TestCase):
    def test_deterministic_routing_and_receipts(self):
        a1 = (1, "first commercial lot", "segA", row(acc_no(5), "ex99.htm", cik="30", ftype="EX-99.1"))
        a2 = (2, "first batch", "segB", s.normalise_row({"adsh": acc_no(5), "file_name": "d8k.htm", "ciks": ["7", "30"],
                                                          "file_date": "2016-03-01", "form": "8-K", "file_type": "8-K"}))
        drop = (1, "first commercial lot", "segA", row(acc_no(6), form="8-K/A"))
        for order in ([a1, a2, drop], [drop, a2, a1]):
            acc, drops, anomalies = s.build_accessions(order)
            a = acc[acc_no(5)]
            self.assertEqual(a.routing_cik, "0000000007")  # ciks[0] of row with smallest file_name (d8k.htm)
            self.assertEqual(a.tier, 1)
            self.assertEqual(drops[0]["reason"], "FORM_OUT_OF_SCOPE")
            self.assertEqual(drops[0]["segment"], "segA")
            self.assertEqual([n["field"] for n in anomalies], ["ciks[0]"])
        self.assertEqual(s.archive_url(a.routing_cik, a.adsh, "d8k.htm"),
                         "https://www.sec.gov/Archives/edgar/data/7/000000000116000005/d8k.htm")


class TestPacket(unittest.TestCase):
    def good(self):
        url = "https://www.sec.gov/Archives/edgar/data/1/000000000118000004/ex99.htm"
        return {"packet_id": "P01",
                "anchor": {"cik": "0000000001", "accession": "0000000001-18-000004", "form": "8-K", "document": "ex99.htm",
                           "url": url, "filing_date": "2018-04-03", "acceptance_et": "2018-04-03 16:31:02",
                           "claimed_release": {"date": "2018-04-03", "evidence_id": "E1"}},
                "cutoff": s.decision_cutoff("2018-04-03", "2018-04-03 16:31:02"),
                "clock_status": "filing_and_acceptance", "unresolved": [],
                "evidence": [{"evidence_id": "E1", "category": "event_claim", "cik": "0000000001",
                              "accession": "0000000001-18-000004", "document": "ex99.htm", "url": url,
                              "filing_date": "2018-04-03", "acceptance_et": "2018-04-03 16:31:02",
                              "locator": "EX-99.1, paragraph 2", "doc_sha256": "a" * 64,
                              "statement": "[ISSUER] states it completed an initial production run of a coating material.",
                              "quote": "completed its first commercial lot"}],
                "documents_examined": [{"accession": "0000000001-18-000004", "form": "8-K", "filing_date": "2018-04-03",
                                        "acceptance_et": "2018-04-03 16:31:02"}]}

    def test_valid(self):
        self.assertEqual(s.validate_packet(self.good(), ["Acme Widgets", "AWX"]), [])

    def test_anchor_out_of_window_and_cutoff_tamper(self):
        p = self.good()
        p["cutoff"]["cutoff_utc"] = "2018-04-03T23:59:59Z"
        errs = " | ".join(s.validate_packet(p, []))
        self.assertIn("cutoff_utc does not recompute", errs)
        p2 = self.good()
        p2["anchor"]["filing_date"] = "2015-12-31"
        self.assertIn("anchor outside discovery window", " | ".join(s.validate_packet(p2, [])))

    def test_clock_unknown_must_be_explicit(self):
        p = self.good()
        p["anchor"]["acceptance_et"] = None
        p["cutoff"] = s.decision_cutoff("2018-04-03", None)
        errs = " | ".join(s.validate_packet(p, []))
        self.assertIn("clock_status inconsistent", errs)
        self.assertIn("acceptance_time_unknown", errs)
        p["clock_status"] = "filing_date_only"
        p["unresolved"] = ["acceptance_time_unknown"]
        p["documents_examined"] = [{"accession": "0000000001-18-000003", "form": "10-Q", "filing_date": "2018-04-03"}]
        errs2 = s.validate_packet(p, [])
        self.assertTrue(any("examined document" in e for e in errs2))  # same-day doc without acceptance stamp

    def test_price_process_and_reconciliation(self):
        p = self.good()
        p["evidence"][0]["statement"] = "Shares closed at $4.10 per share; matched tier 1 query."
        p["evidence"][0]["category"] = "cash"
        p["anchor"]["claimed_release"] = {"date": "2018-04-05", "evidence_id": "E9"}
        p["notes"] = "x"
        p["unresolved"] = ["re_anchored_earlier"]
        errs = " | ".join(s.validate_packet(p, []))
        for frag in ("share-price", "process detail", "not cited as event_claim", "claimed release after cutoff",
                     "lacks evidence_id", "forbidden key", "not in vocabulary"):
            self.assertIn(frag, errs)


class FakeResp:
    def __init__(self, status, body, headers):
        self.status, self._body = status, body
        self.headers = Message()
        for k, v in headers.items():
            self.headers[k] = v

    def read(self, n=-1):
        return self._body if n < 0 else self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def open(self, req, timeout=None):
        self.calls += 1
        kind, status, body, headers = self.script.pop(0)
        if kind == "err":
            hdr = Message()
            for k, v in headers.items():
                hdr[k] = v
            raise urllib.error.HTTPError(req.full_url, status, "err", hdr, io.BytesIO(body))
        return FakeResp(status, body, headers)


class TestClient(unittest.TestCase):
    URL = "https://www.sec.gov/Archives/edgar/data/1/000000000118000004/ex99.htm"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = self._tmp.name
        self.spec = os.path.join(self.d, "spec.md")
        self.runner = os.path.join(self.d, "runner.py")
        for p, t in ((self.spec, "spec"), (self.runner, "runner")):
            with open(p, "w") as f:
                f.write(t)
        self.ua = "Example Research ops@example.invalid"
        self.rel = os.path.join(self.d, "release.json")
        self.release({})
        self._old = os.environ.pop("SEC_USER_AGENT", None)
        os.environ["SEC_USER_AGENT"] = self.ua

    def tearDown(self):
        os.environ.pop("SEC_USER_AGENT", None)
        if self._old is not None:
            os.environ["SEC_USER_AGENT"] = self._old

    def release(self, over):
        body = {"release": "QUERY_RELEASE", "spec_sha256": s.sha256_file(self.spec),
                "code_sha256": s.sha256_file(s.__file__), "runner_sha256": s.sha256_file(self.runner),
                "user_agent_sha256": hashlib.sha256(self.ua.encode()).hexdigest(), "routes": ["archive_doc"]}
        body.update(over)
        with open(self.rel, "w") as f:
            json.dump(body, f)

    def client(self):
        return s.Client(self.spec, self.runner, self.rel, self.d)

    def test_release_binding(self):
        self.client()
        for k in ("spec_sha256", "code_sha256", "runner_sha256", "user_agent_sha256"):
            self.release({k: "0" * 64})
            with self.assertRaises(s.ReleaseError):
                self.client()
        self.release({"routes": []})
        with self.assertRaises(s.ReleaseError):
            self.client()

    def test_url_rules(self):
        c = self.client()
        for bad in ("http://www.sec.gov/Archives/edgar/data/1/000000000118000004/ex99.htm",
                    "https://www.sec.gov:8443/Archives/edgar/data/1/000000000118000004/ex99.htm",
                    self.URL + "?x=1", self.URL + "#f",
                    "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany",
                    "https://efts.sec.gov/LATEST/search-index?q=x",  # route not released
                    "https://evil.example/Archives/edgar/data/1/000000000118000004/ex99.htm"):
            with self.assertRaises(s.AccessBlocked):
                c.get(bad, "archive_screen", sleep=lambda x: None, opener=FakeOpener([]))
        self.assertEqual(c.total, 0)  # rejected URLs are never charged or sent

    def test_ok_gzip_and_unsupported_encoding(self):
        c = self.client()
        op = FakeOpener([("ok", 200, gzip.compress(b"hello"), {"Content-Encoding": "gzip", "Content-Type": "text/html"}),
                         ("ok", 200, b"x", {"Content-Encoding": "br", "Content-Type": "text/html"})])
        self.assertEqual(c.get(self.URL, "archive_screen", sleep=lambda x: None, opener=op), b"hello")
        with self.assertRaises(s.AccessBlocked):
            c.get(self.URL, "archive_screen", sleep=lambda x: None, opener=op)
        self.assertEqual(s.decode_body(zlib.compress(b"z"), "deflate"), b"z")

    def test_denial_html_200_is_sticky(self):
        c = self.client()
        op = FakeOpener([("ok", 200, b"<html>Your Request Originates from an Undeclared Automated Tool</html>", {"Content-Type": "text/html"})])
        with self.assertRaises(s.AccessBlocked):
            c.get(self.URL, "archive_screen", sleep=lambda x: None, opener=op)
        self.assertTrue(os.path.exists(os.path.join(self.d, "DENIAL.json")))
        op2 = FakeOpener([("ok", 200, b"fine", {})])
        with self.assertRaises(s.AccessBlocked):
            c.get(self.URL, "archive_screen", sleep=lambda x: None, opener=op2)
        self.assertEqual(op2.calls, 0)
        with self.assertRaises(s.AccessBlocked):
            self.client()

    def test_html_where_json_expected_is_denial(self):
        self.assertTrue(s.looks_denied(200, "text/html", b"<html>ok</html>", "submissions"))
        self.assertFalse(s.looks_denied(200, "application/json", b"{}", "submissions"))

    def test_redirect_denies(self):
        c = self.client()
        with self.assertRaises(s.AccessBlocked):
            c.get(self.URL, "archive_screen", sleep=lambda x: None, opener=FakeOpener([("err", 301, b"", {"Location": "https://x"})]))
        self.assertTrue(os.path.exists(os.path.join(self.d, "DENIAL.json")))

    def test_retry_after_and_cap(self):
        c = self.client()
        waits = []
        op = FakeOpener([("err", 429, b"", {"Retry-After": "15"}), ("ok", 200, b"done", {})])
        self.assertEqual(c.get(self.URL, "archive_screen", sleep=waits.append, opener=op), b"done")
        self.assertIn(15.0, waits)
        op2 = FakeOpener([("err", 503, b"", {})] * 4)
        waits2 = []
        with self.assertRaises(s.AccessBlocked):
            c.get(self.URL, "archive_screen", sleep=waits2.append, opener=op2)
        self.assertEqual(op2.calls, 4)  # 1 + 3 retries, all charged
        self.assertEqual([w for w in waits2 if w >= 10], [10, 30, 120])
        op3 = FakeOpener([("err", 429, b"", {"Retry-After": "900"})])
        with self.assertRaises(s.AccessBlocked):
            c.get(self.URL, "archive_screen", sleep=lambda x: None, opener=op3)
        self.assertFalse(os.path.exists(os.path.join(self.d, "DENIAL.json")))

    def test_budget_charged_before_send(self):
        c = self.client()
        c.total = s.HARD_TOTAL
        op = FakeOpener([("ok", 200, b"x", {})])
        with self.assertRaises(s.BudgetExhausted):
            c.get(self.URL, "archive_screen", sleep=lambda x: None, opener=op)
        self.assertEqual(op.calls, 0)

    def test_retry_after_http_date(self):
        now = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        self.assertEqual(s.retry_after_seconds("Thu, 01 Jan 2026 00:00:20 GMT", now), 20.0)
        self.assertIsNone(s.retry_after_seconds("garbage", now))


if __name__ == "__main__":
    unittest.main(verbosity=1)
