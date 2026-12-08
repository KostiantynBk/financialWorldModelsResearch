"""Offline Stage A tests.  INVENTED fixtures only: fake CIKs/accessions/names, in-memory zips, fake transport.
No socket is opened; https_get is never called."""
import hashlib
import io
import json
import os
import ssl
import tempfile
import unittest
import warnings
import zipfile

import stage_a_runner as s

import socket


def _no_network(*a, **k):
    raise AssertionError("network access attempted during offline tests")


socket.socket.connect = _no_network          # any accidental real connection fails the suite
socket.create_connection = _no_network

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
        warnings.simplefilter("ignore")  # duplicate-name fixture
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in members:
                z.writestr(name, data)
    return buf.getvalue()


def ok(body, ctype="application/zip"):
    return s.Response(200, {"content-type": ctype}, body)


def year_rows(y):
    """Invented frame for year y covering the selection rules."""
    a = lambda n: f"00000000{n:02d}-{y % 100:02d}-{n:06d}"
    return [
        # CIK 11: two originals; latest (filed later) has SIC 2810 -> band 2800-2829
        sub_row(a(1), 11, "10-Q", f"{y}0110", f"{y}-01-10 16:00:00.0", "9999"),
        sub_row(a(2), 11, "10-K", f"{y}0301", f"{y}-03-01 08:00:00", "2810"),
        # CIK 12: latest has SIC 9999 (outside); its earlier 2810 must NOT be used
        sub_row(a(3), 12, "10-K", f"{y}0105", f"{y}-01-05 08:00:00", "2810"),
        sub_row(a(4), 12, "10-Q", f"{y}0215", f"{y}-02-15 08:00:00", "9999"),
        # CIK 13 band 2800-2829; same filed date twice -> later acceptance wins
        sub_row(a(5), 13, "10-Q", f"{y}0220", f"{y}-02-20 09:00:00", "2821"),
        sub_row(a(6), 13, "10-Q", f"{y}0220", f"{y}-02-20 17:00:00", "2821"),
        # CIK 14 band 2800-2829 (third member: only two may be selected)
        sub_row(a(7), 14, "10-K", f"{y}0315", f"{y}-03-15 12:00:00", "2800"),
        # CIK 15 band 3670-3679
        sub_row(a(8), 15, "10-K", f"{y}0201", f"{y}-02-01 12:00:00", "3674"),
        # exclusions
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
        script = [ok(make_zip([("sub.txt", sub_bytes(year_rows(y))), ("num.txt", b"x"), ("readme.htm", b"y")]))
                  for y in (2018, 2021, 2024)]
        res, calls = self.run_with(script)
        self.assertEqual(res["run_status"], "COMPLETE")
        self.assertEqual([c[0] for c in calls], [p for _, p in s.PACKAGES])
        self.assertTrue(all(c[1] == UA for c in calls))
        self.assertEqual(res["requests"], {"planned_gets": 3, "retries": 0})
        p = res["packages"][0]
        cov = p["coverage"]
        self.assertEqual(cov["rows_wrong_field_count"], 1)
        self.assertEqual(cov["duplicate_adsh_rows"], 2)
        self.assertEqual(cov["rows_other_form"], 2)  # 10-K/A and 20-F
        self.assertEqual(cov["original_rows_filed_outside_q1"], 1)
        self.assertEqual(cov["original_rows_accepted_after_snapshot"], 1)
        self.assertEqual(cov["original_rows_bad_accepted"], 1)
        self.assertEqual(cov["original_rows_accepted_fractional_suffix"], 1)
        self.assertEqual(cov["ciks_latest_sic_missing_or_malformed"], 1)
        self.assertEqual(cov["ciks_outside_bands"], 1)  # CIK 12 uses its LATEST record (9999)
        bands = {b["band"]: b for b in p["bands"]}
        b28 = bands["2800-2829"]
        self.assertEqual(b28["denominator_ciks"], 3)
        self.assertEqual(len(b28["selected"]), 2)
        expect = sorted(["0000000011", "0000000013", "0000000014"],
                        key=lambda c: hashlib.sha256(f"archive-milestone-v1|2018|2800-2829|{c}".encode()).hexdigest())[:2]
        self.assertEqual([m["cik"] for m in b28["selected"]], expect)
        by = {m["cik"]: m for m in b28["selected"]}
        if "0000000013" in by:
            self.assertEqual(by["0000000013"]["accepted_et"], "2018-02-20 17:00:00")
        if "0000000011" in by:
            self.assertEqual((by["0000000011"]["form"], by["0000000011"]["sic"]), ("10-K", "2810"))
        self.assertEqual(bands["2840-2899"]["unfilled_slots"], 2)
        self.assertEqual(bands["3330-3399"]["denominator_ciks"], 0)  # duplicate-adsh rows excluded
        self.assertEqual(bands["3670-3679"]["selected"][0]["cik"], "0000000015")
        self.assertEqual(res["blocks_selected"], 3 * 3)
        self.assertTrue(p["package"]["zip_sha256"] and p["package"]["member_sha256"])
        txt = self.outputs_text()
        for secret in (CONTACT, s.UA_LABEL, "INVENTED NAME CO", "inv-20180101.xml"):
            self.assertNotIn(secret, txt)
        with open(os.path.join(self.out, "stage-a-ledger.jsonl"), encoding="utf-8") as f:
            ledger = f.read().splitlines()
        self.assertEqual(len(ledger), 3)
        self.assertTrue(all(json.loads(l)["outcome"] == "OK" for l in ledger))
        self.assertTrue(all(x >= 0.5 for x in self.sleeps))  # paced >= 0.55 s between starts

    def test_zero_eligible_is_complete_not_failure(self):
        script = [ok(make_zip([("sub.txt", sub_bytes([]))])) for _ in range(3)]
        res, _ = self.run_with(script)
        self.assertEqual(res["run_status"], "COMPLETE")
        self.assertEqual(res["blocks_selected"], 0)
        self.assertEqual(res["packages"][0]["coverage"]["data_rows"], 0)


class TestStops(Base):
    def assertStop(self, script, code, n_calls):
        res, calls = self.run_with(script)
        self.assertEqual((res["run_status"], res["stop_code"]), ("STOPPED", code))
        self.assertEqual(len(calls), n_calls)
        self.assertTrue(os.path.exists(os.path.join(self.out, "stage-a-result.json")))
        self.assertNotIn(CONTACT, self.outputs_text())
        return res

    def test_denial_403(self):
        self.assertStop([s.Response(403, {}, b"")], "DENIED", 1)

    def test_soft_block_200_html(self):
        self.assertStop([s.Response(200, {"content-type": "text/html"}, b"<html>Undeclared Automated Tool</html>")], "DENIED", 1)

    def test_soft_block_200_plain_html(self):
        self.assertStop([s.Response(200, {"content-type": "text/html"}, b"<html>welcome</html>")], "DENIED", 1)

    def test_redirect_refused(self):
        self.assertStop([s.Response(301, {}, b"")], "REDIRECT_REFUSED", 1)

    def test_404(self):
        self.assertStop([s.Response(404, {}, b"")], "ROUTE_UNAVAILABLE", 1)

    def test_tls_error_not_retried(self):
        self.assertStop([ssl.SSLCertVerificationError("bad cert")], "TLS_ERROR", 1)

    def test_compressed_cap(self):
        self.assertStop([s.Response(200, {"content-type": "application/zip", "content-length": str(31 * s.MIB)},
                                    b"", truncated=True)], "SCOPE_CAP_EXCEEDED", 1)

    def test_encoding(self):
        self.assertStop([s.Response(200, {"content-type": "application/zip", "content-encoding": "gzip"}, b"PK\x03\x04")],
                        "ENCODING_UNSUPPORTED", 1)

    def test_retry_then_ok_and_global_cap(self):
        good = lambda: ok(make_zip([("sub.txt", sub_bytes([]))]))
        res, calls = self.run_with([s.Response(503, {}, b""), good(), OSError("reset"), good(),
                                    s.Response(429, {"retry-after": "15"}, b""), good()])
        self.assertEqual(res["run_status"], "COMPLETE")
        self.assertEqual(res["requests"], {"planned_gets": 3, "retries": 3})
        for w in (10, 30, 120):  # last one is max(120, Retry-After 15)
            self.assertIn(w, self.sleeps)

    def test_retry_cap(self):
        res = self.assertStop([s.Response(503, {}, b"")] * 4, "RETRY_CAP", 4)
        self.assertEqual(res["requests"]["retries"], 3)

    def test_retry_after_too_long(self):
        self.assertStop([s.Response(429, {"retry-after": "900"}, b"")], "TEMPORARY_UNAVAILABLE", 1)

    def test_stop_midway_keeps_completed_year(self):
        res = self.assertStop([ok(make_zip([("sub.txt", sub_bytes(year_rows(2018)))])), s.Response(403, {}, b"")], "DENIED", 2)
        self.assertEqual(res["completed_years"], [2018])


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

    def test_schema_mismatch_in_run(self):
        bad = ok(make_zip([("sub.txt", sub_bytes([], header=["adsh", "cik"]))]))
        res, calls = self.run_with([bad])
        self.assertEqual((res["stop_code"], len(calls)), ("SCHEMA_MISMATCH", 1))

    def test_socket_guard_active(self):
        with self.assertRaises(AssertionError):
            s.https_get("/files/dera/data/financial-statement-data-sets/2018q1.zip", UA)

    def test_classify_misc(self):
        self.assertEqual(s.classify(ok(b"not a zip", "application/octet-stream")), "PACKAGE_MALFORMED")
        self.assertEqual(s.classify(s.Response(418, {}, b"")), "HTTP_UNEXPECTED")
        self.assertEqual(s.classify(ok(b"PK\x03\x04", "application/zip")), "OK")


if __name__ == "__main__":
    unittest.main(verbosity=1)
