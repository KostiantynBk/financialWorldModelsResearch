"""Offline Stage B2 tests.  INVENTED fixtures only (fake CIKs 201-206, fake accessions, invented index/document HTML).
A socket guard makes any real connection attempt fail the suite; the transport is faked."""
import copy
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

import stage_b2_runner as s  # noqa: E402

CONTACT = "ops@example.invalid"
UA = f"{s.UA_LABEL} {CONTACT}"


def A(cik, yy, n):
    return f"{str(cik).zfill(10)}-{yy:02d}-{n:06d}"


def qrow(seq, year, cik, acc, form, fdate, acc_raw, pdoc, prefix=True):
    return {"seq": seq, "year": year, "cik": str(cik).zfill(10), "accession": acc, "form": form, "filing_date": fdate,
            "acceptance_raw": acc_raw, "acceptance_basis": "x", "as_of": "x", "primary_document": pdoc, "flags": [],
            "sources": ["root_recent"], "in_b2_prefix": prefix}


def b1_result(rows):
    rows = copy.deepcopy(rows)
    return {"run_status": "COMPLETE", "queue_status": "COMPLETE_RUN", "queue": rows, "queue_sha256": s.queue_hash(rows)}


def index_html(form, fdate, accepted, docs):
    rows = "".join(f'<tr><td scope="row">{sq}</td><td scope="row">{d}</td><td scope="row"><a href="{h}">'
                   f'{h.split("/")[-1]}</a></td><td scope="row">{t}</td><td scope="row">100</td></tr>'
                   for sq, d, h, t in docs)
    acc_block = f'<div class="infoHead">Accepted</div><div class="info">{accepted}</div>' if accepted else ""
    return (f'<html><body><div id="formName"><strong>Form {form}</strong> - Report</div>'
            f'<div class="formGrouping"><div class="infoHead">Filing Date</div><div class="info">{fdate}</div>'
            f'{acc_block}</div><table class="tableFile" summary="Document Format Files"><tr><th scope="col">Seq</th>'
            f'<th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>{rows}</table>'
            f'<table class="tableFile" summary="Data Files"><tr><td>9</td><td>x</td><td><a href="/x">x</a></td>'
            f'<td>EX-101.INS</td><td>1</td></tr></table></body></html>').encode()


def ok(body, ctype="text/html"):
    return s.Response(200, {"content-type": ctype}, body if isinstance(body, bytes) else body.encode(), body_started=True)


def path(cik, acc, fn):
    return f"/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{fn}"


ACC1, ACC2, ACC3, ACC4 = A(201, 18, 1), A(202, 21, 1), A(203, 24, 1), A(204, 18, 2)
ROWS = [qrow(1, 2018, 201, ACC1, "8-K", "2018-04-02", "2018-04-02T16:30:12.000Z", "d8k.htm"),
        qrow(2, 2021, 202, ACC2, "10-Q", "2021-05-10", "2021-05-10T20:01:02.000Z", "missing.htm"),
        qrow(3, 2024, 203, ACC3, "8-K", "2024-06-03", "2024-06-03T12:00:00.000Z", "e.htm"),
        qrow(4, 2018, 204, ACC4, "10-K", "2018-06-01", "2018-06-01T12:00:00.000Z", "k.htm"),
        qrow(5, 2021, 205, A(205, 21, 1), "8-K", "2021-07-01", "2021-07-01T12:00:00.000Z", "z.htm", prefix=False)]
D1 = "/Archives/edgar/data/201/000000020118000001/"
IDX1 = index_html("8-K", "2018-04-02", "2018-04-02 16:30:12", [
    ("1", "Current report", "/ix?doc=" + D1 + "d8k.htm", "8-K"),
    ("2", "Press release", D1 + "ex991.htm", "EX-99.1"),
    ("3", "Press release", D1 + "ex992.htm", "EX-99.2"),
    ("4", "Slides", D1 + "ex993.htm", "EX-99.3"),
    ("5", "Slides", D1 + "ex994.pdf", "EX-99.4"),
    ("6", "Other folder", "/Archives/edgar/data/201/000000020118000999/x.htm", "EX-10.1"),
    ("", "Complete submission text file", D1 + "0000000201-18-000001.txt", "")])
PRIMARY1 = ("<html><head><title>first batch</title><script>var a='first commercial lot';</script></head><body>"
            "<p>SENTINEL-FAR-TEXT should never be stored because it is far away from any clue phrase in this "
            "invented filing body which continues with many words one two three four five six seven eight nine ten "
            "eleven twelve thirteen fourteen fifteen.</p><p>The Company completed its First Production‑Scale\n"
            "   Batch of coated powder.</p><ix:header>first commercial batch</ix:header></body></html>")
EX991 = ("<html><body><p>We shipped the first batch to a customer. Later first batches followed. Contact "
         "ir@example.com or 555-123-4567. Our shares closed at $4.10 per share. Revenue of $2.0 million.</p>"
         "<p>Unauthorized access to our systems is a risk.</p></body></html>")
EX992 = "<html><body><p>No clue here.</p></body></html>"
IDX2 = index_html("10-Q", "2021-05-10", "2021-05-10 16:01:02",
                  [("1", "Quarterly report", "/Archives/edgar/data/202/000000020221000001/q.htm", "10-Q")])
IDX3 = index_html("8-K/A", "2024-06-03", "2024-06-03 12:00:00",
                  [("1", "Amended", "/Archives/edgar/data/203/000000020324000001/e.htm", "8-K/A")])


def world():
    return {path(201, ACC1, f"{ACC1}-index.htm"): [ok(IDX1)],
            path(201, ACC1, "d8k.htm"): [ok(PRIMARY1)],
            path(201, ACC1, "ex991.htm"): [ok(EX991)],
            path(201, ACC1, "ex992.htm"): [ok(EX992)],
            path(202, ACC2, f"{ACC2}-index.htm"): [ok(IDX2)],
            path(202, ACC2, "q.htm"): [ok("<p>Quarterly text with first commercial production run achieved.</p>")],
            path(203, ACC3, f"{ACC3}-index.htm"): [ok(IDX3)],
            path(204, ACC4, f"{ACC4}-index.htm"): [s.Response(404, {}, b"")]}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.tmp.name
        self.spec, self.scope, self.input = (os.path.join(d, n) for n in ("spec.md", "scope.md", "b1.json"))
        for p, t in ((self.spec, "invented spec"), (self.scope, "invented scope")):
            with open(p, "w") as f:
                f.write(t)
        self.out = os.path.join(d, "out")
        self.marker = os.path.join(d, "markers", "b2.attempt")
        os.makedirs(os.path.dirname(self.marker))
        self.sleeps, self.clock, self.calls = [], [0.0], []
        self.set_input(ROWS)

    def set_input(self, rows, raw=None):
        self.b1 = raw if raw is not None else b1_result(rows)
        with open(self.input, "w") as f:
            json.dump(self.b1, f)

    def release(self, **over):
        rel = {"label": s.RELEASE_LABEL, "runner_sha256": s.sha256_file(s.__file__),
               "spec_sha256": s.sha256_file(self.spec), "scope_sha256": s.sha256_file(self.scope),
               "input_sha256": s.sha256_file(self.input), "queue_sha256": self.b1.get("queue_sha256"),
               "attempt_marker_path": self.marker}
        rel.update(over)
        return rel

    def run_with(self, routes, release=None, ua=UA):
        self.calls = []

        def transport(p, ua_, limit):
            self.calls.append((p, limit))
            assert ua_ == ua
            item = routes[p].pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        def sleep(x):
            self.sleeps.append(x)
            self.clock[0] += x

        def mono():
            self.clock[0] += 0.01
            return self.clock[0]

        return s.run_stage_b2(approved_user_agent=ua, reviewed_release=release or self.release(), out_dir=self.out,
                              _transport=transport, _sleep=sleep, _monotonic=mono, _spec_path=self.spec,
                              _scope_path=self.scope, _input_path=self.input)

    def outputs(self):
        txt = ""
        for n in os.listdir(self.out):
            with open(os.path.join(self.out, n), encoding="utf-8") as f:
                txt += f.read()
        return txt


class TestGate(Base):
    def test_user_agent(self):
        for bad in (CONTACT, f"{s.UA_LABEL} a@b.invalid\nX: y", None):
            with self.assertRaises(s.StageBStop) as cm:
                self.run_with({}, ua=bad)
            self.assertEqual(cm.exception.code, "RELEASE_INVALID")

    def test_hashes_queue_and_marker(self):
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with({}, release={"label": "nope"})
        self.assertEqual(cm.exception.code, "RELEASE_MISSING")
        for k in ("runner_sha256", "spec_sha256", "scope_sha256", "input_sha256"):
            with self.assertRaises(s.StageBStop) as cm:
                self.run_with({}, release=self.release(**{k: "0" * 64}))
            self.assertEqual((cm.exception.code, cm.exception.detail), ("RELEASE_HASH_MISMATCH", k))
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with({}, release=self.release(queue_sha256="1" * 64))
        self.assertEqual(cm.exception.code, "INPUT_QUEUE_HASH_MISMATCH")
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with({}, release=self.release(queue_sha256=None))
        self.assertEqual(cm.exception.code, "RELEASE_INVALID")
        self.assertFalse(os.path.exists(self.marker))
        with open(self.marker, "w") as f:
            f.write("used")
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with(world())
        self.assertEqual(cm.exception.code, "ATTEMPT_MARKER_EXISTS")
        self.assertEqual(self.calls, [])

    def test_tampered_queue_and_bad_input(self):
        raw = b1_result(ROWS)
        raw["queue"][0]["accession"] = A(201, 18, 77)
        self.set_input(None, raw=raw)
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with({})
        self.assertEqual(cm.exception.code, "INPUT_QUEUE_HASH_MISMATCH")
        for raw in (dict(b1_result(ROWS), queue_status="PARTIAL_RUN_STOPPED"),
                    b1_result([dict(ROWS[0], filing_date="2018-10-01")]),
                    b1_result([dict(ROWS[0], primary_document="../x")]),
                    b1_result([ROWS[0], dict(ROWS[0], seq=2)])):
            self.set_input(None, raw=raw)
            with self.assertRaises(s.StageBStop) as cm:
                self.run_with({})
            self.assertEqual(cm.exception.code, "INPUT_INVALID")

    def test_out_dir_not_empty(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "k"), "w") as f:
            f.write("x")
        with self.assertRaises(s.StageBStop) as cm:
            self.run_with(world())
        self.assertEqual(cm.exception.code, "OUT_DIR_NOT_EMPTY")


class TestWorld(Base):
    def setUp(self):
        super().setUp()
        self.res = self.run_with(world())
        self.r = {x["accession"]: x for x in self.res["accessions"]}

    def test_request_sequence_and_caps(self):
        self.assertEqual(self.res["run_status"], "COMPLETE")
        self.assertEqual([c[0] for c in self.calls], [
            path(201, ACC1, f"{ACC1}-index.htm"), path(201, ACC1, "d8k.htm"), path(201, ACC1, "ex991.htm"),
            path(201, ACC1, "ex992.htm"), path(202, ACC2, f"{ACC2}-index.htm"), path(202, ACC2, "q.htm"),
            path(203, ACC3, f"{ACC3}-index.htm"), path(204, ACC4, f"{ACC4}-index.htm")])
        self.assertEqual(self.calls[0][1], s.MAX_INDEX_BYTES)
        self.assertEqual(self.calls[1][1], s.MAX_DOC_BYTES)
        self.assertEqual(self.res["requests"]["planned_gets"], 8)
        self.assertNotIn(A(205, 21, 1), self.outputs())
        self.assertTrue(all(x >= 0.5 for x in self.sleeps))

    def test_accession_one_hits_and_omissions(self):
        r = self.r[ACC1]
        self.assertTrue(r["screenable"])
        self.assertEqual(r["acceptance_resolution"], "b1_literal_equals_index_et")
        self.assertEqual(r["omissions"], {"links_outside_accession_folder": 1, "ex99_non_text_format": 1,
                                          "ex99_over_cap": 1})
        prim, ex1, ex2 = r["documents"]
        self.assertEqual((prim["role"], prim["filename"]), ("primary", "d8k.htm"))
        self.assertEqual({h["phrase"]: h["count"] for h in prim["hits"]},
                         {"first production-scale batch": 1, "first production scale batch": 1})
        self.assertEqual({h["phrase"]: h["count"] for h in ex1["hits"]}, {"first batch": 1})
        self.assertIn("first batch", ex1["hits"][0]["locators"][0]["snippet"])
        self.assertEqual(ex2["hits"], [])
        self.assertEqual(r["documents_with_hits"], 2)
        self.assertEqual(len(prim["sha256"]), 64)

    def test_redaction_and_no_raw_text(self):
        txt = self.outputs()
        for secret in ("SENTINEL-FAR-TEXT", "sentinel far text", "ir@example.com", "555 123 4567", "4.10", CONTACT,
                       s.UA_LABEL, "<p>"):
            self.assertNotIn(secret, txt, secret)
        self.assertIn("[redacted-contact]", self.r[ACC1]["documents"][1]["hits"][0]["locators"][0]["snippet"])

    def test_other_accessions(self):
        r2 = self.r[ACC2]
        self.assertTrue(r2["screenable"])
        self.assertIn("primary_resolved_from_index_type", r2["flags"])
        self.assertEqual(r2["acceptance_resolution"], "b1_utc_converted_equals_index_et")
        self.assertEqual({h["phrase"] for h in r2["documents"][0]["hits"]},
                         {"first commercial production run", "first commercial production"})
        self.assertEqual((self.r[ACC3]["screenable"], self.r[ACC3]["unscreenable_reason"]),
                         (False, "parent_form_mismatch"))
        self.assertEqual(self.r[ACC3]["documents"], [])
        self.assertEqual(self.r[ACC4]["unscreenable_reason"], "index_gap_not_found")

    def test_summary_and_ledger(self):
        sm = self.res["summary"]
        self.assertEqual((sm["prefix_size"], sm["accessions_attempted"], sm["accessions_screenable"]), (4, 4, 2))
        self.assertEqual(sm["unscreenable_by_reason"], {"parent_form_mismatch": 1, "index_gap_not_found": 1})
        self.assertEqual((sm["accessions_with_any_clue"], sm["ciks_with_any_clue"]), (2, 2))
        self.assertEqual(sm["phrase_totals"]["first batch"], {"tier": 2, "documents": 1, "occurrences": 1})
        self.assertIn("does not establish", self.res["interpretation_note"])
        with open(os.path.join(self.out, "b2-ledger.jsonl")) as f:
            led = [json.loads(l) for l in f]
        self.assertEqual(len(led), 8)
        allowed = {"utc", "route", "kind", "attempt", "outcome", "status", "bytes", "sha256", "reason"}
        self.assertTrue(all(set(e) <= allowed for e in led))


class TestChecks(Base):
    def one(self, idx_bytes, docs=None, row=None):
        row = row or ROWS[0]
        self.set_input([dict(row, seq=1)])
        routes = {path(201, row["accession"], f"{row['accession']}-index.htm"): [ok(idx_bytes)]}
        routes.update(docs or {})
        return self.run_with(routes)

    def test_acceptance_outside_window(self):
        res = self.one(index_html("8-K", "2018-04-02", "2018-10-01 09:00:00", []))
        self.assertEqual(res["accessions"][0]["unscreenable_reason"], "index_acceptance_outside_window")

    def test_filing_date_mismatch(self):
        res = self.one(index_html("8-K", "2018-04-03", "2018-04-03 09:00:00", []))
        self.assertEqual(res["accessions"][0]["unscreenable_reason"], "index_filing_date_mismatch")

    def test_missing_acceptance_flagged_not_dropped(self):
        idx = index_html("8-K", "2018-04-02", None, [("1", "r", D1 + "d8k.htm", "8-K")])
        res = self.one(idx, {path(201, ACC1, "d8k.htm"): [ok("<p>nothing</p>")]})
        a = res["accessions"][0]
        self.assertIn("acceptance_uncertain_index_has_no_accepted_time", a["flags"])
        self.assertEqual((a["screenable"], a["acceptance_resolution"]), (True, "index_acceptance_missing"))

    def test_primary_not_in_index(self):
        res = self.one(index_html("8-K", "2018-04-02", "2018-04-02 16:30:12", [("1", "r", D1 + "ex.htm", "EX-99.1")]))
        self.assertEqual(res["accessions"][0]["unscreenable_reason"], "primary_not_in_index")

    def test_non_text_primary(self):
        idx = index_html("8-K", "2018-04-02", "2018-04-02 16:30:12", [("1", "r", D1 + "d8k.pdf", "8-K")])
        res = self.one(idx, row=dict(ROWS[0], primary_document="d8k.pdf"))
        a = res["accessions"][0]
        self.assertEqual((a["screenable"], a["documents"][0]["status"]), (False, "SKIPPED_NON_TEXT_FORMAT"))

    def test_doc_over_cap_is_gap(self):
        idx = index_html("8-K", "2018-04-02", "2018-04-02 16:30:12", [("1", "r", D1 + "d8k.htm", "8-K")])
        res = self.one(idx, {path(201, ACC1, "d8k.htm"): [s.Response(200, {"content-length": str(9 * s.MIB)}, b"",
                                                                       truncated=True)]})
        self.assertEqual(res["accessions"][0]["documents"][0]["status"], "GAP_RESPONSE_CAP")
        self.assertEqual(res["accessions"][0]["unscreenable_reason"], "no_document_screened")

    def test_unparseable_index_run_stops(self):
        rows = [qrow(i, 2018, 200 + i, A(200 + i, 18, i), "8-K", "2018-05-01", "2018-05-01T12:00:00Z", "a.htm")
                for i in range(1, 5)]
        self.set_input(rows)
        routes = {path(200 + i, A(200 + i, 18, i), f"{A(200 + i, 18, i)}-index.htm"): [ok("<html>unknown page</html>")]
                  for i in range(1, 5)}
        res = self.run_with(routes)
        self.assertEqual((res["stop_code"], len(self.calls)), ("SUSPECTED_SOFT_BLOCK", 3))
        self.assertEqual(len(res["accessions_not_attempted"]), 1)

    def test_ordinary_unauthorized_word_is_not_denial(self):
        self.assertEqual(s.classify(ok("<p>Unauthorized access and access denied risks.</p>")), "OK")


class TestStops(Base):
    def stop(self, items, code, n):
        self.set_input([dict(ROWS[0], seq=1)])
        res = self.run_with({path(201, ACC1, f"{ACC1}-index.htm"): list(items)})
        self.assertEqual((res["run_status"], res["stop_code"], len(self.calls)), ("STOPPED", code, n))
        self.assertNotIn(CONTACT, self.outputs())
        return res

    def test_soft_block(self):
        self.stop([ok("<html>Your Request Originates from an Undeclared Automated Tool</html>")], "DENIED", 1)

    def test_rate_page(self):
        self.stop([ok("<title>SEC.gov | Request Rate Threshold Exceeded</title>")], "DENIED", 1)

    def test_403(self):
        self.stop([s.Response(403, {}, b"")], "DENIED", 1)

    def test_redirect(self):
        self.stop([s.Response(301, {}, b"")], "REDIRECT_REFUSED", 1)

    def test_tls(self):
        self.stop([ssl.SSLCertVerificationError("x")], "TLS_ERROR", 1)

    def test_body_incomplete(self):
        res = self.stop([s.Response(200, {}, b"<html>part", body_started=True, body_error="TimeoutError")],
                        "BODY_INCOMPLETE", 1)
        self.assertEqual(res["requests"]["retries"], 0)

    def test_encoding(self):
        self.stop([s.Response(200, {"content-encoding": "gzip"}, b"x", body_started=True)], "ENCODING_UNSUPPORTED", 1)

    def test_retry_then_result(self):
        self.set_input([dict(ROWS[3], seq=1)])
        res = self.run_with({path(204, ACC4, f"{ACC4}-index.htm"): [ConnectionResetError("x"), s.Response(404, {}, b"")]})
        self.assertEqual((res["run_status"], res["requests"]["retries"]), ("COMPLETE", 1))
        self.assertIn(10, self.sleeps)

    def test_retry_after_bound(self):
        self.stop([s.Response(503, {"retry-after": "121"}, b"")], "TEMPORARY_UNAVAILABLE", 1)

    def test_persistent(self):
        self.stop([s.Response(503, {}, b""), s.Response(502, {}, b"")], "TEMPORARY_PERSISTENT", 2)

    def test_global_retry_cap(self):
        old, s.MAX_TOTAL_RETRIES = s.MAX_TOTAL_RETRIES, 0
        try:
            self.stop([s.Response(503, {}, b"")], "RETRY_CAP", 1)
        finally:
            s.MAX_TOTAL_RETRIES = old

    def test_planned_cap_is_gap(self):
        self.set_input([dict(ROWS[0], seq=1)])
        old, s.MAX_PLANNED_GETS = s.MAX_PLANNED_GETS, 0
        try:
            res = self.run_with({})
        finally:
            s.MAX_PLANNED_GETS = old
        self.assertEqual((res["run_status"], res["accessions"][0]["unscreenable_reason"]),
                         ("COMPLETE", "index_gap_planned_cap"))

    def test_byte_budget_is_gap(self):
        self.set_input([dict(ROWS[0], seq=1)])
        old, s.MAX_TOTAL_BODY_BYTES = s.MAX_TOTAL_BODY_BYTES, s.MAX_INDEX_BYTES - 1
        try:
            res = self.run_with({})
        finally:
            s.MAX_TOTAL_BODY_BYTES = old
        self.assertEqual((res["accessions"][0]["unscreenable_reason"], len(self.calls)), ("index_gap_byte_budget", 0))


class TestScreen(unittest.TestCase):
    def test_boundaries_and_caps(self):
        norm = s.normalize("First  Batch. first batches. first-batch. First—Batch " + "first batch " * 20)
        hits = {h["phrase"]: h for h in s.screen(norm)}
        self.assertEqual(hits["first batch"]["count"], 23)
        self.assertEqual(len(hits["first batch"]["locators"]), 3)
        many = s.normalize(" ".join(p for _, p in s.PHRASES))
        self.assertEqual(sum(1 for h in s.screen(many) for l in h["locators"] if "snippet" in l), s.MAX_SNIPPETS_PER_DOC)

    def test_redaction(self):
        words = "the stock closed at $ 4.10 and revenue was $5 million call 555 123 4567 or a@b.com".split(" ")
        out = " ".join(s.redact_words(words))
        for gone in ("4.10", "a@b.com", "555 123 4567"):
            self.assertNotIn(gone, out)
        self.assertIn("[redacted-price]", out)

    def test_href_normalisation(self):
        nd = "000000020118000001"
        self.assertEqual(s.href_to_archive("/ix?doc=/Archives/edgar/data/201/%s/a.htm" % nd, nd), ("201", "a.htm"))
        self.assertIsNone(s.href_to_archive("https://evil.example/Archives/edgar/data/201/%s/a.htm" % nd, nd))
        self.assertIsNone(s.href_to_archive("/Archives/edgar/data/201/000000020118000002/a.htm", nd))
        self.assertIsNone(s.href_to_archive("/Archives/edgar/data/201/%s/../x" % nd, nd))

    def test_acceptance_resolution(self):
        self.assertEqual(s.acceptance_resolution("2021-05-10 16:01:02", "2021-05-10T20:01:02.000Z"),
                         "b1_utc_converted_equals_index_et")
        self.assertEqual(s.acceptance_resolution("2021-05-10 16:01:02", "2021-05-10T16:01:02.000Z"),
                         "b1_literal_equals_index_et")
        self.assertEqual(s.acceptance_resolution("2021-05-10 16:01:02", "2021-05-11T01:00:00Z"), "mismatch")


class FakeHTTPResponse:
    def __init__(self, status, headers, chunks, fail_after=None):
        self.status, self._h, self._c, self._f, self.n = status, headers, list(chunks), fail_after, 0

    def getheaders(self):
        return list(self._h.items())

    def read(self, amt=None):
        if self._f is not None and self.n >= self._f:
            raise TimeoutError("t")
        self.n += 1
        if not self._c:
            return b""
        chunk = self._c[0]
        if amt is not None and len(chunk) > amt:
            self._c[0] = chunk[amt:]
            return chunk[:amt]
        return self._c.pop(0)


class FakeConn:
    plan = None

    def __init__(self, host, port, timeout=None, context=None):
        assert host == "www.sec.gov" and port == 443
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname

    def request(self, method, p, headers=None):
        assert method == "GET" and set(headers) == {"User-Agent", "Accept-Encoding", "Connection"}

    def getresponse(self):
        return FakeConn.plan

    def close(self):
        pass


class TestTransport(unittest.TestCase):
    def setUp(self):
        self._o = http.client.HTTPSConnection
        http.client.HTTPSConnection = FakeConn
        self.addCleanup(setattr, http.client, "HTTPSConnection", self._o)

    def get(self, plan, limit=s.MAX_INDEX_BYTES):
        FakeConn.plan = plan
        return s.https_get(path(201, ACC1, "a.htm"), UA, limit)

    def test_mid_body_and_caps(self):
        r = self.get(FakeHTTPResponse(200, {"Content-Length": "100"}, [b"abc"], fail_after=1))
        self.assertEqual((r.body_error, s.classify(r)), ("TimeoutError", "BODY_INCOMPLETE"))
        big = FakeHTTPResponse(200, {"Content-Length": str(2 * s.MIB)}, [b"x"])
        self.assertEqual((self.get(big).truncated, big.n), (True, 0))
        r3 = self.get(FakeHTTPResponse(200, {}, [b"x" * 70000]), limit=65536)
        self.assertEqual((r3.truncated, len(r3.body)), (True, 65536))

    def test_socket_guard(self):
        http.client.HTTPSConnection = self._o
        with self.assertRaises(AssertionError):
            s.https_get(path(201, ACC1, "a.htm"), UA, 10)


if __name__ == "__main__":
    unittest.main(verbosity=1)
