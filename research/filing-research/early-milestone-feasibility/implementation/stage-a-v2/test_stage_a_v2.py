"""Offline Stage A v2 tests.  INVENTED fixtures only: fake CIKs/accessions/names, in-memory zips, fake transport and
a fake HTTPSConnection.  A socket guard makes any real connection attempt fail the suite."""
import hashlib
import http.client
import io
import json
import os
import socket
import ssl
import tempfile
import unittest
import warnings
import zipfile


def _no_network(*a, **k):
    raise AssertionError("network access attempted during offline tests")


socket.socket.connect = _no_network
socket.create_connection = _no_network

import stage_a_runner_v2 as s  # noqa: E402

CONTACT = "ops@example.invalid"
UA = f"{s.UA_LABEL} {CONTACT}"


def sub_row(adsh, cik, form, filed, accepted, sic, name="INVENTED NAME CO"):
    vals = {c: "" for c in s.SUB_COLUMNS}
    vals.update(adsh=adsh, cik=str(cik), name=name, form=form, filed=filed, accepted=accepted, sic=sic,
                prevrpt="0", detail="0", instance="inv-20180101.xml", nciks="1")
    return "\t".join(vals[c] for c in s.SUB_COLUMNS)


def sub_bytes(rows, header=None):
    hdr = "\t".join(header or s.SUB_COLUMNS)
    return ("\n".join([hdr] + rows) + "\n").encode("utf-8")


def make_zip(members):
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in members:
                z.writestr(name, data)
    return buf.getvalue()


def ok(body, ctype="application/zip"):
    return s.Response(200, {"content-type": ctype}, body, body_started=True)


def acc(y, n):
    return f"00000000{n % 100:02d}-{y % 100:02d}-{n:06d}"


def year_rows(y):
    a = lambda n: acc(y, n)
    return [
        sub_row(a(1), 11, "10-Q", f"{y}0110", f"{y}-01-10 16:00:00.0", "9999"),
        sub_row(a(2), 11, "10-K", f"{y}0301", f"{y}-03-01 08:00:00", "2810"),
        sub_row(a(3), 12, "10-K", f"{y}0105", f"{y}-01-05 08:00:00", "2810"),
        sub_row(a(4), 12, "10-Q", f"{y}0215", f"{y}-02-15 08:00:00", "9999"),
        sub_row(a(5), 13, "10-Q", f"{y}0220", f"{y}-02-20 09:00:00", "2821"),
        sub_row(a(6), 13, "10-Q", f"{y}0220", f"{y}-02-20 17:00:00", "2821"),
        sub_row(a(7), 14, "10-K", f"{y}0315", f"{y}-03-15 12:00:00", "2800"),
        sub_row(a(8), 15, "10-K", f"{y}0201", f"{y}-02-01 12:00:00", "3674"),
        sub_row(a(9), 16, "10-K/A", f"{y}0201", f"{y}-02-01 12:00:00", "2810"),
        sub_row(a(10), 17, "10-K", f"{y - 1}1231", f"{y - 1}-12-31 12:00:00", "2810"),
        sub_row(a(11), 18, "10-Q", f"{y}0331", f"{y}-04-01 00:00:01", "2810"),
        sub_row(a(12), 19, "10-Q", f"{y}0301", "bad-timestamp", "2810"),
        sub_row(a(13), 20, "10-K", f"{y}0301", f"{y}-03-01 12:00:00", ""),
        sub_row(a(14), 21, "10-K", f"{y}0301", f"{y}-03-01 12:00:00", "3340"),
        sub_row(a(14), 22, "10-K", f"{y}0301", f"{y}-03-01 12:00:00", "3340"),
        "too\tfew\tfields",
        sub_row(a(15), 23, "20-F", f"{y}0301", f"{y}-03-01 12:00:00", "2810"),
    ]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.tmp.name
        self.spec, self.scope = os.path.join(d, "spec.md"), os.path.join(d, "scope.md")
        for p, t in ((self.spec, "invented spec"), (self.scope, "invented scope")):
            with open(p, "w") as f:
                f.write(t)
        self.release = {"label": s.RELEASE_LABEL, "runner_sha256": s.sha256_file(s.__file__),
                        "spec_sha256": s.sha256_file(self.spec), "scope_sha256": s.sha256_file(self.scope)}
        self.out = os.path.join(d, "out")
        self.sleeps, self.clock = [], [0.0]

    def run_with(self, script, **kw):
        calls = []

        def transport(path, ua):
            calls.append((path, ua))
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        def sleep(x):
            self.sleeps.append(x)
            self.clock[0] += x

        def mono():
            self.clock[0] += 0.01
            return self.clock[0]

        res = s.run_stage_a(approved_user_agent=kw.get("ua", UA), reviewed_release=kw.get("release", self.release),
                            out_dir=self.out, _transport=transport, _sleep=sleep, _monotonic=mono,
                            _spec_path=self.spec, _scope_path=self.scope)
        return res, calls

    def outputs_text(self):
        txt = ""
        for n in os.listdir(self.out):
            with open(os.path.join(self.out, n), encoding="utf-8") as f:
                txt += f.read()
        return txt

    def ledger(self):
        with open(os.path.join(self.out, "stage-a-ledger.jsonl"), encoding="utf-8") as f:
            return [json.loads(l) for l in f.read().splitlines()]


class TestPinned(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(s.MAX_COMPRESSED_BYTES, 128 * 1024 * 1024)
        self.assertEqual(s.MAX_SUB_BYTES, 48 * 1024 * 1024)
        self.assertEqual((s.MAX_PLANNED_GETS, s.MAX_TOTAL_RETRIES, s.MAX_ARCHIVE_BODY_READS), (3, 3, 3))
        self.assertTrue(s.SCOPE_PATH.endswith("ARCHIVE-PILOT-SCOPE-v2.md"))
        self.assertEqual(s.SPEC_FILENAME, "STAGE-A-SPEC-v2.md")
        self.assertEqual([y for y, _ in s.PACKAGES], [2018, 2021, 2024])


class TestGate(Base):
    def test_bad_user_agents_rejected_before_network(self):
        for bad in ("ops@example.invalid", f"{s.UA_LABEL} ", f"{s.UA_LABEL} a@b.invalid\r\nX: y",
                    f"{s.UA_LABEL} a@b.invalid c@d.invalid", "Other Label a@b.invalid", None):
            with self.assertRaises(s.StageAStop) as cm:
                self.run_with([], ua=bad)
            self.assertEqual(cm.exception.code, "RELEASE_INVALID")
        self.assertFalse(os.path.exists(self.out))

    def test_release_missing_or_mismatch(self):
        with self.assertRaises(s.StageAStop) as cm:
            self.run_with([], release=None)
        self.assertEqual(cm.exception.code, "RELEASE_MISSING")
        for k in ("runner_sha256", "spec_sha256", "scope_sha256"):
            rel = dict(self.release, **{k: "0" * 64})
            with self.assertRaises(s.StageAStop) as cm:
                self.run_with([], release=rel)
            self.assertEqual((cm.exception.code, cm.exception.detail), ("RELEASE_HASH_MISMATCH", k))
        self.assertFalse(os.path.exists(self.out))

    def test_out_dir_not_empty(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "keep.txt"), "w") as f:
            f.write("pre-existing")
        with self.assertRaises(s.StageAStop) as cm:
            self.run_with([])
        self.assertEqual(cm.exception.code, "OUT_DIR_NOT_EMPTY")
        self.assertEqual(os.listdir(self.out), ["keep.txt"])


class TestHappyPath(Base):
    def test_full_run_selection_and_hygiene(self):
        script = [ok(make_zip([("sub.txt", sub_bytes(year_rows(y))), ("num.txt", b"x")])) for y in (2018, 2021, 2024)]
        res, calls = self.run_with(script)
        self.assertEqual(res["run_status"], "COMPLETE")
        self.assertEqual([c[0] for c in calls], [p for _, p in s.PACKAGES])
        self.assertEqual(res["requests"], {"planned_gets": 3, "retries": 0, "archive_body_reads": 3})
        p = res["packages"][0]
        cov = p["coverage"]
        self.assertEqual(cov["rows_wrong_field_count"], 1)
        self.assertEqual(cov["duplicate_adsh_rows"], 2)
        self.assertEqual(cov["rows_other_form"], 2)
        self.assertEqual(cov["original_rows_filed_outside_q1"], 1)
        self.assertEqual(cov["original_rows_accepted_at_or_after_snapshot"], 1)
        self.assertEqual(cov["original_rows_bad_accepted"], 1)
        self.assertEqual(cov["original_rows_accepted_fractional_suffix"], 1)
        self.assertEqual(cov["ciks_latest_sic_missing_or_malformed"], 1)
        self.assertEqual(cov["ciks_outside_bands"], 1)
        bands = {b["band"]: b for b in p["bands"]}
        expect = sorted(["0000000011", "0000000013", "0000000014"],
                        key=lambda c: hashlib.sha256(f"archive-milestone-v1|2018|2800-2829|{c}".encode()).hexdigest())[:2]
        self.assertEqual([m["cik"] for m in bands["2800-2829"]["selected"]], expect)
        self.assertEqual(bands["2800-2829"]["denominator_ciks"], 3)
        self.assertEqual(bands["2840-2899"]["unfilled_slots"], 2)
        self.assertEqual(res["blocks_selected"], 9)
        txt = self.outputs_text()
        for secret in (CONTACT, s.UA_LABEL, "INVENTED NAME CO", "inv-20180101.xml"):
            self.assertNotIn(secret, txt)
        self.assertTrue(all(e["outcome"] == "OK" and e["body_started"] for e in self.ledger()))
        self.assertTrue(all(x >= 0.5 for x in self.sleeps))

    def test_zero_eligible_is_complete_not_failure(self):
        res, _ = self.run_with([ok(make_zip([("sub.txt", sub_bytes([]))])) for _ in range(3)])
        self.assertEqual((res["run_status"], res["blocks_selected"]), ("COMPLETE", 0))


class TestFractionalPrecision(unittest.TestCase):
    """Invented tie and cutoff checks: fractions are preserved, snapshot is accepted < YYYY-04-01 00:00:00."""

    def frame(self, rows, year=2021):
        out = s.select_frame(sub_bytes(rows), year)
        return out, {m["cik"]: m for b in out["bands"] for m in b["selected"]}

    def test_fraction_breaks_same_second_tie(self):
        y = 2021
        rows = [sub_row(acc(y, 31), 30, "10-Q", f"{y}0210", f"{y}-02-10 10:00:00.5", "2810"),
                sub_row(acc(y, 32), 30, "10-Q", f"{y}0210", f"{y}-02-10 10:00:00.25", "2810")]
        _, sel = self.frame(rows)
        # truncating fractions would tie and pick the larger accession (..32); full precision picks .5 (..31)
        self.assertEqual(sel["0000000030"]["accession"], acc(y, 31))
        self.assertEqual(sel["0000000030"]["accepted_et"], f"{y}-02-10 10:00:00.5")

    def test_exact_equal_times_fall_back_to_accession(self):
        y = 2021
        rows = [sub_row(acc(y, 41), 40, "10-Q", f"{y}0210", f"{y}-02-10 10:00:00", "2810"),
                sub_row(acc(y, 42), 40, "10-Q", f"{y}0210", f"{y}-02-10 10:00:00.0", "2810")]
        _, sel = self.frame(rows)
        self.assertEqual(sel["0000000040"]["accession"], acc(y, 42))

    def test_end_exclusive_snapshot(self):
        y = 2024
        rows = [sub_row(acc(y, 51), 50, "10-K", f"{y}0331", f"{y}-03-31 23:59:59.999999", "2810"),
                sub_row(acc(y, 52), 52, "10-K", f"{y}0331", f"{y}-04-01 00:00:00", "2810"),
                sub_row(acc(y, 53), 53, "10-K", f"{y}0331", f"{y}-04-01 00:00:00.0", "2810"),
                sub_row(acc(y, 54), 54, "10-K", f"{y}0331", f"{y}-03-31 23:59:59.5", "2811")]
        out, _ = self.frame(rows, y)
        self.assertEqual(out["coverage"]["original_rows_accepted_at_or_after_snapshot"], 2)
        self.assertEqual(out["coverage"]["eligible_original_rows"], 2)
        self.assertEqual(out["bands"][0]["denominator_ciks"], 2)  # CIKs 50 and 54 (23:59:59.5 kept, not truncated)

    def test_parse_accepted(self):
        d, frac = s.parse_accepted("2018-03-31 23:59:59.5")
        self.assertEqual((d.microsecond, frac), (500000, True))
        self.assertEqual(s.parse_accepted("2018-03-31 23:59:59")[1], False)
        self.assertEqual(s.parse_accepted("2018-03-31 23:59:59.1234567"), (None, None))
        self.assertEqual(s.parse_accepted("2018-02-30 10:00:00"), (None, None))


class TestStops(Base):
    def assertStop(self, script, code, n_calls):
        res, calls = self.run_with(script)
        self.assertEqual((res["run_status"], res["stop_code"]), ("STOPPED", code))
        self.assertEqual(len(calls), n_calls)
        self.assertTrue(os.path.exists(os.path.join(self.out, "stage-a-result.json")))
        self.assertNotIn(CONTACT, self.outputs_text())
        return res

    def test_interrupted_200_body_recorded_not_retried(self):
        partial = s.Response(200, {"content-type": "application/zip", "content-length": "5000"}, b"PK\x03\x04part",
                             body_started=True, body_error="TimeoutError")
        res = self.assertStop([partial, ok(b"never used")], "BODY_INCOMPLETE", 1)
        self.assertEqual(res["requests"], {"planned_gets": 1, "retries": 0, "archive_body_reads": 1})
        (e,) = self.ledger()
        self.assertEqual((e["status"], e["outcome"], e["bytes"], e["body_error"], e["sha256"]),
                         (200, "BODY_INCOMPLETE", 8, "TimeoutError", None))
        self.assertNotIn("PK", json.dumps(e))  # no body bytes dumped

    def test_short_body_not_retried(self):
        short = s.Response(200, {"content-type": "application/zip"}, b"PK\x03\x04", body_started=True, body_error="ShortBody")
        self.assertStop([short], "BODY_INCOMPLETE", 1)

    def test_pre_body_failures_retried(self):
        good = lambda: ok(make_zip([("sub.txt", sub_bytes([]))]))
        res, calls = self.run_with([OSError("connect reset"), good(), s.Response(503, {}, b""), good(),
                                    s.Response(429, {"retry-after": "15"}, b""), good()])
        self.assertEqual(res["run_status"], "COMPLETE")
        self.assertEqual(res["requests"], {"planned_gets": 3, "retries": 3, "archive_body_reads": 3})
        for w in (10, 30, 120):
            self.assertIn(w, self.sleeps)

    def test_declared_over_cap_not_read(self):
        res = self.assertStop([s.Response(200, {"content-type": "application/zip", "content-length": str(129 * s.MIB)},
                                          b"", truncated=True)], "SCOPE_CAP_EXCEEDED", 1)
        self.assertEqual(res["requests"]["archive_body_reads"], 0)

    def test_denial_403(self):
        self.assertStop([s.Response(403, {}, b"")], "DENIED", 1)

    def test_soft_block_200_html(self):
        self.assertStop([s.Response(200, {"content-type": "text/html"}, b"<html>Undeclared Automated Tool</html>",
                                    body_started=True)], "DENIED", 1)

    def test_soft_block_partial_html_still_denied(self):
        self.assertStop([s.Response(200, {"content-type": "text/html"}, b"<html>Request Rate Threshold",
                                    body_started=True, body_error="TimeoutError")], "DENIED", 1)

    def test_redirect(self):
        self.assertStop([s.Response(301, {}, b"")], "REDIRECT_REFUSED", 1)

    def test_404(self):
        self.assertStop([s.Response(404, {}, b"")], "ROUTE_UNAVAILABLE", 1)

    def test_tls_error_not_retried(self):
        self.assertStop([ssl.SSLCertVerificationError("bad cert")], "TLS_ERROR", 1)

    def test_retry_cap(self):
        res = self.assertStop([s.Response(503, {}, b"")] * 4, "RETRY_CAP", 4)
        self.assertEqual(res["requests"]["retries"], 3)

    def test_retry_after_too_long(self):
        self.assertStop([s.Response(429, {"retry-after": "900"}, b"")], "TEMPORARY_UNAVAILABLE", 1)

    def test_stop_midway_keeps_completed_year(self):
        res = self.assertStop([ok(make_zip([("sub.txt", sub_bytes(year_rows(2018)))])), s.Response(403, {}, b"")], "DENIED", 2)
        self.assertEqual(res["completed_years"], [2018])


class FakeHTTPResponse:
    def __init__(self, status, headers, chunks, fail_after=None, exc=TimeoutError):
        self.status, self._headers, self._chunks = status, headers, list(chunks)
        self._fail_after, self._exc, self._n = fail_after, exc, 0

    def getheaders(self):
        return list(self._headers.items())

    def read(self, amt=None):
        if self._fail_after is not None and self._n >= self._fail_after:
            raise self._exc("read timed out")
        self._n += 1
        return self._chunks.pop(0) if self._chunks else b""


class FakeConn:
    plan = None

    def __init__(self, host, port, timeout=None, context=None):
        assert host == "www.sec.gov" and port == 443 and context.check_hostname
        assert context.verify_mode == ssl.CERT_REQUIRED

    def request(self, method, path, headers=None):
        assert method == "GET" and set(headers) == {"User-Agent", "Accept-Encoding", "Connection"}
        if FakeConn.plan == "pre_body_error":
            raise ConnectionResetError("reset before response")

    def getresponse(self):
        return FakeConn.plan

    def close(self):
        pass


class TestTransport(unittest.TestCase):
    """https_get against a fake HTTPSConnection: mid-body errors are returned, pre-body errors raised."""

    def setUp(self):
        self._orig = http.client.HTTPSConnection
        http.client.HTTPSConnection = FakeConn
        self.addCleanup(setattr, http.client, "HTTPSConnection", self._orig)

    def get(self, plan):
        FakeConn.plan = plan
        return s.https_get(s.PACKAGES[0][1], UA)

    def test_mid_body_timeout_returned_not_raised(self):
        r = self.get(FakeHTTPResponse(200, {"Content-Type": "application/zip", "Content-Length": "100"},
                                      [b"PK\x03\x04" + b"x" * 10], fail_after=1))
        self.assertEqual((r.status, r.body_started, r.body_error, len(r.body)), (200, True, "TimeoutError", 14))
        self.assertEqual(s.classify(r), "BODY_INCOMPLETE")

    def test_short_body_detected(self):
        r = self.get(FakeHTTPResponse(200, {"Content-Type": "application/zip", "Content-Length": "100"}, [b"PK\x03\x04abc"]))
        self.assertEqual((r.body_error, s.classify(r)), ("ShortBody", "BODY_INCOMPLETE"))

    def test_complete_body(self):
        r = self.get(FakeHTTPResponse(200, {"Content-Type": "application/zip", "Content-Length": "7"}, [b"PK\x03\x04abc"]))
        self.assertEqual((r.body_error, r.body_started, s.classify(r)), (None, True, "OK"))

    def test_declared_over_cap_not_read(self):
        resp = FakeHTTPResponse(200, {"Content-Length": str(129 * s.MIB)}, [b"should not be read"])
        r = self.get(resp)
        self.assertEqual((r.truncated, r.body_started, r.body, resp._n), (True, False, b"", 0))

    def test_pre_body_error_raised(self):
        with self.assertRaises(ConnectionResetError):
            self.get("pre_body_error")

    def test_non_200_body_not_archive(self):
        r = self.get(FakeHTTPResponse(503, {"Retry-After": "5"}, [b"busy"]))
        self.assertEqual((r.body_started, s.classify(r)), (False, "TEMPORARY"))


class TestPackage(Base):
    def test_member_rules(self):
        for members in ([("num.txt", b"x")], [("sub.txt", b"a"), ("sub.txt", b"b")],
                        [("sub.txt", b"a"), ("x/SUB.txt", b"b")]):
            with self.assertRaises(s.StageAStop) as cm:
                s.read_sub_member(make_zip(members))
            self.assertEqual(cm.exception.code, "PACKAGE_MALFORMED")
        with self.assertRaises(s.StageAStop) as cm:
            s.read_sub_member(b"PK\x03\x04garbage")
        self.assertEqual(cm.exception.code, "PACKAGE_MALFORMED")

    def test_sub_size_cap(self):
        old = s.MAX_SUB_BYTES
        s.MAX_SUB_BYTES = 100
        try:
            with self.assertRaises(s.StageAStop) as cm:
                s.read_sub_member(make_zip([("sub.txt", b"x" * 1000)]))
            self.assertEqual(cm.exception.code, "SCOPE_CAP_EXCEEDED")
        finally:
            s.MAX_SUB_BYTES = old

    def test_schema(self):
        with self.assertRaises(s.StageAStop) as cm:
            s.select_frame(sub_bytes([], header=list(s.SUB_COLUMNS[:-1])), 2018)
        self.assertEqual(cm.exception.code, "SCHEMA_MISMATCH")
        with self.assertRaises(s.StageAStop) as cm:
            s.select_frame(b"\xff\xfe", 2018)
        self.assertEqual(cm.exception.code, "SCHEMA_MISMATCH")

    def test_socket_guard_active(self):
        with self.assertRaises(AssertionError):
            s.https_get(s.PACKAGES[0][1], UA)


if __name__ == "__main__":
    unittest.main(verbosity=1)
