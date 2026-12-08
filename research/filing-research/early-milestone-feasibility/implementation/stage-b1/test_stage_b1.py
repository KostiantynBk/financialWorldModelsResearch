"""Offline Stage B1 tests.  INVENTED fixtures only (fake CIKs 101-106, fake accessions, fake current-company fields).
A socket guard makes any real connection attempt fail the suite; the transport is faked."""
import gzip
import http.client
import json
import os
import socket
import ssl
import tempfile
import unittest


def _no_network(*a, **k):
    raise AssertionError("network access attempted during offline tests")


socket.socket.connect = _no_network
socket.create_connection = _no_network

import stage_b1_runner as s  # noqa: E402

CONTACT = "ops@example.invalid"
UA = f"{s.UA_LABEL} {CONTACT}"
FUTURE_ACC = "0000000101-26-000001"
FUTURE_IN_PAGE = "0000000101-19-000099"


def c10(n):
    return str(n).zfill(10)


def frame(blocks):
    pk = []
    for y in s.YEARS:
        sel = [{"cik": c10(c), "accession": "x", "form": "10-K", "filed": "x", "accepted_et": "x", "sic": "2810",
                "rank_sha256": "x"} for yy, c in blocks if yy == y]
        pk.append({"year": y, "bands": [{"band": "2800-2829", "selected": sel}]})
    return {"run_status": "COMPLETE", "completed_years": list(s.YEARS), "blocks_selected": len(blocks), "packages": pk}


def cols(rows):
    out = {k: [] for k in s.REQUIRED_COLUMNS}
    out.update(size=[], reportDate=[], items=[])
    for a, f, acc, form, pdoc in rows:
        out["accessionNumber"].append(a)
        out["filingDate"].append(f)
        out["acceptanceDateTime"].append(acc)
        out["form"].append(form)
        out["primaryDocument"].append(pdoc)
        out["size"].append(123)
        out["reportDate"].append("2099-01-01")
        out["items"].append("SECRET ITEMS")
    return out


def root(cik, recent_rows, files=()):
    return {"cik": str(cik), "name": "SECRET CURRENT NAME", "tickers": ["SCRT"], "exchanges": ["Nasdaq"],
            "sic": "9999", "formerNames": [{"name": "SECRET OLD"}],
            "filings": {"recent": cols(recent_rows), "files": list(files)}}


def page_entry(cik, n, a, b):
    return {"name": f"CIK{c10(cik)}-submissions-{n:03d}.json", "filingCount": 5, "filingFrom": a, "filingTo": b}


def jresp(obj, status=200, gz=False):
    body = json.dumps(obj).encode()
    hdr = {"content-type": "application/json"}
    if gz:
        body = gzip.compress(body)
        hdr["content-encoding"] = "gzip"
    return s.Response(status, hdr, body, body_started=status == 200)


def A(cik, yy, n):
    return f"{c10(cik)}-{yy:02d}-{n:06d}"


BLOCKS = [(2018, 101), (2018, 102), (2021, 102), (2021, 103), (2024, 104)]
P101_2 = [
    (A(101, 18, 1), "2018-04-02", "2018-04-02T16:30:00.000Z", "8-K", "ex8k.htm"),
    (A(101, 18, 2), "2018-05-10", "2018-05-10T12:00:00.250Z", "10-Q", "q1.htm"),
    (A(101, 18, 3), "2018-05-10", "2018-05-10T12:00:00.000Z", "10-Q/A", "q1a.htm"),
    (A(101, 18, 4), "2018-03-30", "2018-03-30T12:00:00.000Z", "10-K", "k.htm"),
    (A(101, 18, 5), "2018-04-01", "2018-04-01T02:00:00.000Z", "8-K", "a.htm"),      # ambiguous (start edge)
    (A(101, 18, 6), "2018-09-30", "2018-10-01T03:00:00.000Z", "8-K", "b.htm"),      # ambiguous (end edge)
    (A(101, 18, 7), "2018-06-01", "", "8-K", "c.htm"),                               # missing
    (A(101, 18, 8), "2018-06-02", "2018-06-02 10:00:00", "8-K", "d.htm"),            # malformed
    (A(101, 18, 9), "2018-06-03", "2018-06-03T15:00:00.000Z", "8-K", "../x.htm"),    # unsafe filename
    (A(101, 18, 10), "2018-09-30", "2018-09-30T23:30:00.000Z", "8-K", "e.htm"),     # in (ET 19:30)
    (FUTURE_IN_PAGE, "2019-01-15", "2019-01-15T12:00:00.000Z", "10-K", "fut.htm"),  # after window: uncounted
]
ROOT101 = root(101, [(FUTURE_ACC, "2026-02-01", "2026-02-01T12:00:00.000Z", "25-NSE", "f.xml"),
                     (A(101, 24, 1), "2024-03-01", "2024-03-01T12:00:00.000Z", "10-K", "k24.htm")],
               [page_entry(101, 1, "2010-01-01", "2017-12-31"), page_entry(101, 2, "2018-01-01", "2019-06-30"),
                page_entry(101, 3, "2019-07-01", "2023-12-31"),
                {"name": "CIK0000000999-submissions-001.json", "filingFrom": "2018-01-01", "filingTo": "2018-12-31"}])
ROOT102 = root(102, [(A(102, 26, 1), "2026-01-01", "2026-01-01T12:00:00.000Z", "8-K", "z.htm"),
                     (A(102, 21, 1), "2021-07-01", "2021-07-01T13:00:00.000Z", "10-Q", "q.htm"),
                     (A(102, 18, 1), "2018-08-01", "2018-08-01T13:00:00.000Z", "10-Q", "q.htm"),
                     (A(102, 17, 1), "2017-01-01", "2017-01-01T13:00:00.000Z", "10-K", "k.htm")])
ROOT103 = root(103, [(A(103, 21, 5), "2021-08-01", "2021-08-01T13:00:00.000Z", "8-K", "r.htm"),
                     (A(103, 21, 6), "2021-06-15", "2021-06-15T13:00:00.000Z", "8-K", "s.htm"),
                     (A(103, 21, 7), "2021-06-20", "2021-06-20T13:00:00.000Z", "8-K", "t.htm")],
               [page_entry(103, 1, "2020-01-01", "2021-06-30")])
P103_1 = [(A(103, 21, 6), "2021-06-15", "2021-06-15T13:00:00.000Z", "8-K", "s.htm"),    # identical -> merged
          (A(103, 21, 7), "2021-06-20", "2021-06-20T14:00:00.000Z", "8-K", "t.htm"),    # contradicts -> excluded
          (A(103, 21, 1), "2021-04-05", "2021-04-05T13:00:00.000Z", "10-K", "k.htm")]


def world():
    return {"/submissions/CIK0000000101.json": [jresp(ROOT101)],
            "/submissions/CIK0000000101-submissions-002.json": [jresp(cols(P101_2))],
            "/submissions/CIK0000000102.json": [jresp(ROOT102, gz=True)],
            "/submissions/CIK0000000103.json": [jresp(ROOT103)],
            "/submissions/CIK0000000103-submissions-001.json": [jresp(cols(P103_1))],
            "/submissions/CIK0000000104.json": [s.Response(404, {}, b"")]}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.tmp.name
        self.spec, self.scope, self.input = (os.path.join(d, n) for n in ("spec.md", "scope.md", "input.json"))
        for p, t in ((self.spec, "invented spec"), (self.scope, "invented scope")):
            with open(p, "w") as f:
                f.write(t)
        self.out = os.path.join(d, "out")
        self.marker = os.path.join(d, "markers", "b1.attempt")
        os.makedirs(os.path.dirname(self.marker))
        self.sleeps, self.clock, self.calls = [], [0.0], []
        self.set_frame(BLOCKS)

    def set_frame(self, blocks, raw=None):
        with open(self.input, "w") as f:
            json.dump(raw if raw is not None else frame(blocks), f)

    def release(self, **over):
        rel = {"label": s.RELEASE_LABEL, "runner_sha256": s.sha256_file(s.__file__),
               "spec_sha256": s.sha256_file(self.spec), "scope_sha256": s.sha256_file(self.scope),
               "input_sha256": s.sha256_file(self.input), "attempt_marker_path": self.marker}
        rel.update(over)
        return rel

    def run_with(self, routes, release=None, ua=UA):
        self.calls = []

        def transport(path, ua_):
            self.calls.append(path)
            assert ua_ == ua
            item = routes[path].pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        def sleep(x):
            self.sleeps.append(x)
            self.clock[0] += x

        def mono():
            self.clock[0] += 0.01
            return self.clock[0]

        return s.run_stage_b1(approved_user_agent=ua, reviewed_release=release or self.release(), out_dir=self.out,
                              _transport=transport, _sleep=sleep, _monotonic=mono, _spec_path=self.spec,
                              _scope_path=self.scope, _input_path=self.input)

    def outputs(self):
        txt = ""
        for n in os.listdir(self.out):
            with open(os.path.join(self.out, n), encoding="utf-8") as f:
                txt += f.read()
        return txt

    def ledger(self):
        with open(os.path.join(self.out, "b1-ledger.jsonl"), encoding="utf-8") as f:
            return [json.loads(l) for l in f.read().splitlines()]


class TestGate(Base):
    def test_user_agent(self):
        for bad in (CONTACT, f"{s.UA_LABEL} a@b.invalid\r\nX: y", "Other a@b.invalid", None):
            with self.assertRaises(s.StageBStop) as cm:
                self.run_with({}, ua=bad)
            self.assertEqual(cm.exception.code, "RELEASE_INVALID")
        self.assertFalse(os.path.exists(self.marker))

    def test_release_hashes_and_marker_path(self):
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with({}, release={"label": "X"})
        self.assertEqual(cm.exception.code, "RELEASE_MISSING")
        for k in ("runner_sha256", "spec_sha256", "scope_sha256", "input_sha256"):
            with self.assertRaises(s.StageBStop) as cm:
                self.run_with({}, release=self.release(**{k: "0" * 64}))
            self.assertEqual((cm.exception.code, cm.exception.detail), ("RELEASE_HASH_MISMATCH", k))
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with({}, release=self.release(attempt_marker_path="relative.marker"))
        self.assertEqual(cm.exception.code, "RELEASE_INVALID")
        self.assertFalse(os.path.exists(self.marker))
        self.assertFalse(os.path.exists(self.out))

    def test_marker_is_one_use(self):
        with open(self.marker, "w") as f:
            f.write("used")
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with(world())
        self.assertEqual(cm.exception.code, "ATTEMPT_MARKER_EXISTS")
        self.assertEqual(self.calls, [])

    def test_out_dir_not_empty(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "keep"), "w") as f:
            f.write("x")
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with(world())
        self.assertEqual(cm.exception.code, "OUT_DIR_NOT_EMPTY")
        self.assertFalse(os.path.exists(self.marker))

    def test_input_invalid(self):
        bad = [dict(frame(BLOCKS), run_status="STOPPED"), dict(frame(BLOCKS), blocks_selected=99),
               frame([(2018, 101), (2018, 101)])]
        f = frame(BLOCKS)
        f["packages"][0]["bands"][0]["selected"][0]["cik"] = "12x"
        bad.append(f)
        for raw in bad:
            self.set_frame(None, raw=raw)
            with self.assertRaises(s.StageBStop) as cm:
                self.run_with({})
            self.assertEqual(cm.exception.code, "INPUT_INVALID")


class TestWorld(Base):
    def setUp(self):
        super().setUp()
        self.res = self.run_with(world())
        self.q = {r["accession"]: r for r in self.res["queue"]}

    def test_request_order_reuse(self):
        self.assertEqual(self.res["run_status"], "COMPLETE")
        self.assertEqual(self.calls, ["/submissions/CIK0000000101.json", "/submissions/CIK0000000101-submissions-002.json",
                                      "/submissions/CIK0000000102.json", "/submissions/CIK0000000103.json",
                                      "/submissions/CIK0000000103-submissions-001.json", "/submissions/CIK0000000104.json"])
        self.assertEqual(self.res["requests"]["planned_gets"], 6)
        self.assertTrue(os.path.exists(self.marker))
        self.assertTrue(all(x >= 0.5 for x in self.sleeps))

    def test_filtering_and_receipts(self):
        for k in (A(101, 18, 1), A(101, 18, 2), A(101, 18, 9), A(101, 18, 10), A(102, 18, 1), A(102, 21, 1),
                  A(103, 21, 5), A(103, 21, 6), A(103, 21, 1)):
            self.assertIn(k, self.q)
        for k in (A(101, 18, 3), A(101, 18, 4), A(101, 18, 5), A(101, 18, 6), A(101, 18, 7), A(101, 18, 8),
                  A(103, 21, 7), A(102, 17, 1)):
            self.assertNotIn(k, self.q)
        c = self.res["counts"]
        self.assertEqual((c["in_window_other_or_amended_form"], c["excluded_acceptance_ambiguous"],
                          c["excluded_acceptance_missing"], c["excluded_acceptance_malformed"],
                          c["merged_duplicate_rows"], c["contradictory_rows_excluded"]), (1, 2, 1, 1, 1, 1))
        reasons = {(r["accession"], r["reason"]) for r in self.res["excluded_receipts"]}
        self.assertIn((A(101, 18, 5), "acceptance_ambiguous"), reasons)
        self.assertIn((A(103, 21, 7), "contradictory_metadata"), reasons)
        self.assertIsNone(self.q[A(101, 18, 9)]["primary_document"])
        self.assertEqual(self.q[A(101, 18, 2)]["acceptance_raw"], "2018-05-10T12:00:00.250Z")
        self.assertEqual(self.q[A(103, 21, 6)]["sources"], ["root_recent", "CIK0000000103-submissions-001.json"])

    def test_no_future_or_current_data_stored(self):
        txt = self.outputs()
        for secret in (FUTURE_ACC, FUTURE_IN_PAGE, A(102, 26, 1), A(101, 24, 1), "SECRET", "SCRT", "Nasdaq", "2099",
                       "25-NSE", CONTACT, s.UA_LABEL, "2019-06-30", "2023-12-31", "submissions-003",
                       "2026-01-01", "2026-02-01", "9999-"):
            self.assertNotIn(secret, txt, secret)

    def test_coverage_and_pages(self):
        b = {(x["year"], x["cik"]): x for x in self.res["blocks"]}
        self.assertEqual(b[(2018, c10(101))]["coverage"], "COVERED_BY_DECLARED_RANGES")
        self.assertEqual(b[(2018, c10(101))]["pages"][0]["declared_to_clipped"], "2018-09-30")
        self.assertIn("history_listing_has_invalid_entries", b[(2018, c10(101))]["flags"])
        self.assertEqual(b[(2018, c10(102))]["coverage"], "COVERED_BY_DECLARED_RANGES")
        self.assertEqual(b[(2021, c10(103))]["coverage"], "COVERED_BY_DECLARED_RANGES")
        self.assertEqual(b[(2024, c10(104))]["coverage"], "ROOT_UNAVAILABLE")
        self.assertEqual(self.res["coverage_summary"], {"COVERED_BY_DECLARED_RANGES": 4, "GAP": 0, "ROOT_UNAVAILABLE": 1})

    def test_queue_order_and_hash(self):
        order = [(r["year"], r["accession"]) for r in self.res["queue"]]
        self.assertEqual(order[:2], [(2018, A(101, 18, 1)), (2021, A(103, 21, 1))])
        y2018 = [r for r in self.res["queue"] if r["year"] == 2018]
        self.assertEqual([r["filing_date"] for r in y2018], sorted(r["filing_date"] for r in y2018))
        self.assertTrue(all(r["in_b2_prefix"] for r in self.res["queue"]))
        self.assertEqual(len(self.res["queue_sha256"]), 64)
        self.assertEqual(self.res["queue_status"], "COMPLETE_RUN")
        led = self.ledger()
        self.assertEqual(len(led), 6)
        allowed = {"utc", "route", "kind", "attempt", "outcome", "status", "bytes", "sha256", "reason"}
        self.assertTrue(all(set(e) <= allowed for e in led))


class TestEdges(Base):
    def one(self, cik=105, year=2024):
        self.set_frame([(year, cik)])
        return f"/submissions/CIK{c10(cik)}.json"

    def test_overlap_cap_flagged(self):
        p = self.one()
        files = [page_entry(105, i, f"2024-0{i + 3}-01", f"2024-0{i + 3}-28") for i in range(1, 4)]
        routes = {p: [jresp(root(105, [], files))]}
        for i in (1, 2):
            routes[f"/submissions/CIK0000000105-submissions-00{i}.json"] = [jresp(cols([]))]
        res = self.run_with(routes)
        b = res["blocks"][0]
        self.assertEqual((b["coverage"], b["overlap_pages_not_fetched"], len(b["pages"])), ("GAP", 1, 2))
        self.assertIn("overlap_pages_exceed_cap", b["flags"])

    def test_recent_coverage_semantics(self):
        p = self.one()
        dormant = [(A(105, 24, 1), "2024-01-10", "2024-01-10T12:00:00.000Z", "10-K", "k.htm")]
        res = self.run_with({p: [jresp(root(105, dormant))]})
        self.assertEqual(res["blocks"][0]["coverage"], "COVERED_BY_DECLARED_RANGES")  # recent runs to retrieval time

    def test_recent_starting_after_window_without_pages_is_gap(self):
        p = self.one()
        late = [(A(105, 25, 1), "2025-01-10", "2025-01-10T12:00:00.000Z", "10-K", "k.htm")]
        res = self.run_with({p: [jresp(root(105, late))]})
        self.assertEqual(res["blocks"][0]["coverage"], "GAP")
        self.assertNotIn("2025-01-10", self.outputs())

    def test_missing_page_is_gap(self):
        p = self.one()
        routes = {p: [jresp(root(105, [], [page_entry(105, 1, "2024-01-01", "2024-12-31")]))],
                  "/submissions/CIK0000000105-submissions-001.json": [s.Response(404, {}, b"")]}
        res = self.run_with(routes)
        b = res["blocks"][0]
        self.assertEqual((b["coverage"], b["pages"][0]["status"]), ("GAP", "GAP_NOT_FOUND"))
        self.assertIn("history_page_unusable", b["flags"])

    def test_schema_gap(self):
        p = self.one()
        bad = root(105, [])
        del bad["filings"]["recent"]["acceptanceDateTime"]
        res = self.run_with({p: [jresp(bad)]})
        self.assertEqual((res["ciks"][0]["root"], res["blocks"][0]["coverage"]), ("GAP_SCHEMA", "ROOT_UNAVAILABLE"))

    def test_cik_mismatch(self):
        p = self.one()
        self.assertEqual(self.run_with({p: [jresp(root(999, []))]})["ciks"][0]["root"], "GAP_SCHEMA")

    def test_invalid_json(self):
        p = self.one()
        res = self.run_with({p: [s.Response(200, {"content-type": "application/json"}, b"{not json", body_started=True)]})
        self.assertEqual(res["ciks"][0]["root"], "GAP_SCHEMA")

    def stop(self, items, code, n_calls):
        p = self.one()
        res = self.run_with({p: list(items)})
        self.assertEqual((res["run_status"], res["stop_code"]), ("STOPPED", code))
        self.assertEqual(len(self.calls), n_calls)
        self.assertNotIn(CONTACT, self.outputs())
        self.assertEqual(res["queue_status"], "PARTIAL_RUN_STOPPED")
        return res

    def test_denial(self):
        self.stop([s.Response(403, {}, b"")], "DENIED", 1)

    def test_soft_block(self):
        self.stop([s.Response(200, {"content-type": "text/html"}, b"<html>Undeclared Automated Tool</html>", body_started=True)],
                  "DENIED", 1)

    def test_html_200(self):
        self.stop([s.Response(200, {"content-type": "text/html"}, b"<html>hello</html>", body_started=True)], "DENIED", 1)

    def test_redirect(self):
        self.stop([s.Response(302, {}, b"")], "REDIRECT_REFUSED", 1)

    def test_tls(self):
        self.stop([ssl.SSLCertVerificationError("x")], "TLS_ERROR", 1)

    def test_interrupted_body_no_retry(self):
        res = self.stop([s.Response(200, {"content-type": "application/json"}, b"{\"cik\"", body_started=True,
                                    body_error="TimeoutError")], "BODY_INCOMPLETE", 1)
        self.assertEqual(res["requests"]["retries"], 0)
        self.assertNotIn("cik\\\"", json.dumps(self.ledger()))

    def test_temporary_then_ok_honours_retry_after(self):
        p = self.one()
        res = self.run_with({p: [s.Response(503, {"retry-after": "30"}, b""), jresp(root(105, []))]})
        self.assertEqual((res["run_status"], res["requests"]["retries"]), ("COMPLETE", 1))
        self.assertIn(30, self.sleeps)

    def test_connection_error_waits_at_least_10(self):
        p = self.one()
        self.run_with({p: [ConnectionResetError("x"), jresp(root(105, []))]})
        self.assertIn(10, self.sleeps)

    def test_retry_after_over_120(self):
        self.stop([s.Response(429, {"retry-after": "121"}, b"")], "TEMPORARY_UNAVAILABLE", 1)

    def test_one_retry_per_request(self):
        self.stop([s.Response(503, {}, b""), s.Response(503, {}, b"")], "TEMPORARY_PERSISTENT", 2)

    def test_global_retry_cap(self):
        self.set_frame([(2024, 105), (2024, 106)])
        old, s.MAX_TOTAL_RETRIES = s.MAX_TOTAL_RETRIES, 1
        try:
            res = self.run_with({"/submissions/CIK0000000105.json": [s.Response(503, {}, b""), jresp(root(105, []))],
                                 "/submissions/CIK0000000106.json": [s.Response(503, {}, b"")]})
        finally:
            s.MAX_TOTAL_RETRIES = old
        self.assertEqual((res["stop_code"], len(self.calls), res["ciks_not_attempted"]), ("RETRY_CAP", 3, [c10(106)]))

    def test_planned_cap_is_gap(self):
        self.set_frame([(2024, 105), (2024, 106)])
        old, s.MAX_PLANNED_GETS = s.MAX_PLANNED_GETS, 1
        try:
            res = self.run_with({"/submissions/CIK0000000105.json": [jresp(root(105, []))]})
        finally:
            s.MAX_PLANNED_GETS = old
        self.assertEqual(res["run_status"], "COMPLETE")
        self.assertEqual([c["root"] for c in res["ciks"]], ["OK", "GAP_PLANNED_CAP"])
        self.assertEqual(res["coverage_summary"]["ROOT_UNAVAILABLE"], 1)

    def test_byte_budget_is_gap_before_request(self):
        p = self.one()
        old, s.MAX_TOTAL_BODY_BYTES = s.MAX_TOTAL_BODY_BYTES, s.MAX_RESPONSE_BYTES - 1
        try:
            res = self.run_with({p: []})
        finally:
            s.MAX_TOTAL_BODY_BYTES = old
        self.assertEqual((res["ciks"][0]["root"], len(self.calls)), ("GAP_BYTE_BUDGET", 0))

    def test_declared_over_cap_is_gap(self):
        p = self.one()
        res = self.run_with({p: [s.Response(200, {"content-length": str(9 * s.MIB)}, b"", truncated=True)]})
        self.assertEqual(res["ciks"][0]["root"], "GAP_RESPONSE_CAP")

    def test_gzip_bomb_capped(self):
        p = self.one()
        old, s.MAX_RESPONSE_BYTES = s.MAX_RESPONSE_BYTES, 1000
        try:
            body = gzip.compress(b"{" + b" " * 5000 + b"}")
            res = self.run_with({p: [s.Response(200, {"content-type": "application/json", "content-encoding": "gzip"},
                                                body, body_started=True)]})
        finally:
            s.MAX_RESPONSE_BYTES = old
        self.assertEqual(res["ciks"][0]["root"], "GAP_RESPONSE_CAP")

    def test_unsupported_encoding_stops(self):
        self.stop([s.Response(200, {"content-type": "application/json", "content-encoding": "br"}, b"xx", body_started=True)],
                  "ENCODING_UNSUPPORTED", 1)

    def test_prefix_cap(self):
        p = self.one()
        rows = [(A(105, 24, i), "2024-05-0%d" % i, "2024-05-0%dT12:00:00.000Z" % i, "8-K", "x.htm") for i in range(1, 5)]
        old, s.B2_PREFIX_CAP = s.B2_PREFIX_CAP, 2
        try:
            res = self.run_with({p: [jresp(root(105, rows))]})
        finally:
            s.B2_PREFIX_CAP = old
        self.assertEqual([r["in_b2_prefix"] for r in res["queue"]], [True, True, False, False])
        self.assertEqual(res["b2_prefix"]["outside_prefix"], 2)

    def test_acceptance_window_status(self):
        st, en = s.window(2021)
        self.assertEqual(s.acceptance_window_status("2021-04-01T05:00:00Z", st, en), "in")
        self.assertEqual(s.acceptance_window_status("2021-04-01T03:59:59.9Z", st, en), "ambiguous")
        self.assertEqual(s.acceptance_window_status("2021-03-31T23:00:00Z", st, en), "out")
        self.assertEqual(s.acceptance_window_status("2021-13-01T00:00:00Z", st, en), "malformed")
        self.assertEqual(s.acceptance_window_status(None, st, en), "missing")

    def test_route_patterns(self):
        self.assertTrue(s.ROOT_PATH_RE.match("/submissions/CIK0000000105.json"))
        self.assertFalse(s.PAGE_PATH_RE.match("/submissions/CIK0000000105-submissions-001.json/../x"))
        self.assertFalse(s.ROOT_PATH_RE.match("/submissions/CIK105.json"))


class FakeHTTPResponse:
    def __init__(self, status, headers, chunks, fail_after=None):
        self.status, self._h, self._c, self._f, self.n = status, headers, list(chunks), fail_after, 0

    def getheaders(self):
        return list(self._h.items())

    def read(self, amt=None):
        if self._f is not None and self.n >= self._f:
            raise TimeoutError("read timed out")
        self.n += 1
        return self._c.pop(0) if self._c else b""


class FakeConn:
    plan = None

    def __init__(self, host, port, timeout=None, context=None):
        assert host == "data.sec.gov" and port == 443
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname

    def request(self, method, path, headers=None):
        assert method == "GET" and set(headers) == {"User-Agent", "Accept-Encoding", "Connection"}
        if FakeConn.plan == "pre":
            raise ConnectionResetError("pre-body")

    def getresponse(self):
        return FakeConn.plan

    def close(self):
        pass


class TestTransport(unittest.TestCase):
    def setUp(self):
        self._o = http.client.HTTPSConnection
        http.client.HTTPSConnection = FakeConn
        self.addCleanup(setattr, http.client, "HTTPSConnection", self._o)

    def get(self, plan):
        FakeConn.plan = plan
        return s.https_get("/submissions/CIK0000000105.json", UA)

    def test_mid_body_returned(self):
        r = self.get(FakeHTTPResponse(200, {"Content-Type": "application/json", "Content-Length": "50"}, [b"{\"a\":"], 1))
        self.assertEqual((r.body_error, r.body_started, s.classify(r)), ("TimeoutError", True, "BODY_INCOMPLETE"))

    def test_short_and_over_cap(self):
        self.assertEqual(self.get(FakeHTTPResponse(200, {"Content-Length": "50"}, [b"{}"])).body_error, "ShortBody")
        big = FakeHTTPResponse(200, {"Content-Length": str(9 * s.MIB)}, [b"x"])
        r2 = self.get(big)
        self.assertEqual((r2.truncated, big.n), (True, 0))

    def test_pre_body_raises(self):
        with self.assertRaises(ConnectionResetError):
            self.get("pre")

    def test_socket_guard(self):
        http.client.HTTPSConnection = self._o
        with self.assertRaises(AssertionError):
            s.https_get("/submissions/CIK0000000105.json", UA)


if __name__ == "__main__":
    unittest.main(verbosity=1)
