"""Offline tests on invented index/SGML/events only. No network. Run: python -I code/test_offline.py"""
import gzip
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector  # noqa: E402
import runner    # noqa: E402

# ------------------------------------------------------------------ invented fixtures
IDX_PRE = (
    "Description:           Daily Index of EDGAR Dissemination Feed by Company Name\n"
    "Last Data Received:    December 4, 2026\n"
    "Comments:              invented fixture\n"
    "\n"
    "CIK|Company Name|Form Type|Date Filed|File Name\n"
    "--------------------------------------------------------------------------------\n")


def idx_rows(rows):
    return (IDX_PRE + "\n".join(rows) + "\n").encode()


def acc(i):
    return f"0009999999-26-{i:06d}"


def sgml(accession, cik, name, body_8k, ex99=None, filed="20261204", accept="20261204160501",
         change="20261204", subtype="8-K", extra_docs="", header=True):
    hdr = (f"<SEC-HEADER>{accession}.hdr.sgml : {filed}\n<ACCEPTANCE-DATETIME>{accept}\n"
           f"ACCESSION NUMBER:\t\t{accession}\nCONFORMED SUBMISSION TYPE:\t{subtype}\n"
           f"PUBLIC DOCUMENT COUNT:\t\t3\nCONFORMED PERIOD OF REPORT:\t{filed}\n"
           f"ITEM INFORMATION:\t\tOther Events\nFILED AS OF DATE:\t\t{filed}\nDATE AS OF CHANGE:\t\t{change}\n\n"
           f"FILER:\n\n\tCOMPANY DATA:\t\n\t\tCOMPANY CONFORMED NAME:\t\t\t{name}\n"
           f"\t\tCENTRAL INDEX KEY:\t\t\t{cik:010d}\n</SEC-HEADER>\n") if header else ""
    docs = (f"<DOCUMENT>\n<TYPE>{subtype}\n<SEQUENCE>1\n<FILENAME>form8k.htm\n<DESCRIPTION>8-K\n<TEXT>\n"
            f"<XBRL>\n<html><body>{body_8k}</body></html>\n</XBRL>\n</TEXT>\n</DOCUMENT>\n")
    if ex99 is not None:
        docs += (f"<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<FILENAME>ex99-1.htm\n<DESCRIPTION>PRESS RELEASE\n"
                 f"<TEXT>\n<html><body>{ex99}</body></html>\n</TEXT>\n</DOCUMENT>\n")
    docs += extra_docs
    return (f"<SEC-DOCUMENT>{accession}.txt : {filed}\n{hdr}{docs}</SEC-DOCUMENT>\n").encode()


PLAIN_8K = "<p>Item 8.01 Other Events.</p><p>See Exhibit 99.1.</p>"


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def utcnow(self):
        return f"T+{self.t:.3f}"


class FakeTransport:
    def __init__(self, clock, routes, latency=0.1):
        self.clock, self.routes, self.latency = clock, routes, latency
        self.calls = []

    def get(self, path, cap):
        self.calls.append((path, self.clock.t))
        self.clock.t += self.latency
        spec = self.routes.get(path, {"status": 404})
        r = {"status": spec.get("status"), "wire_bytes": 0, "body": None, "error": spec.get("error"),
             "detail": spec.get("detail"), "content_encoding": spec.get("enc", "identity"),
             "content_type": "text/plain", "tls": "TLSv1.3"}
        body = spec.get("body")
        if r["status"] == 200 and body is not None and not r["error"]:
            wire = gzip.compress(body) if r["content_encoding"] == "gzip" else body
            r["wire_bytes"] = len(wire)
            if len(wire) > cap:
                r["error"] = "oversized"
                r["wire_bytes"] = cap + 1
            else:
                r["body"] = body
        if "wire" in spec:
            r["wire_bytes"] = spec["wire"]
        return r


def stage_of(text, fam=None):
    flags, supp, _ = detector.scan_text(detector.normalize_text(text))
    fl = [f for f in flags if fam is None or f["family"] == fam]
    return [f["stage"] for f in fl], supp


# ------------------------------------------------------------------ detector tests
class DetectorTests(unittest.TestCase):
    def test_positive_complete_prod(self):
        st, _ = stage_of("The Company today announced that it completed its first production run of the new modules.")
        self.assertIn("company_reported_complete", st)

    def test_positive_pilot_scale_pending(self):
        st, _ = stage_of("The Company expects to begin pilot-scale production in the first quarter of 2027.", "PROD")
        self.assertEqual(st, ["pending"])

    def test_merely_planned(self):
        st, _ = stage_of("Over time the Company intends to build a pilot plant.", "PROD")
        self.assertEqual(st, ["planned_only"])

    def test_negated_failed(self):
        st, _ = stage_of("The prototype did not pass the qualification test conducted at the customer facility.",
                         "QUAL")
        self.assertEqual(st, ["negated_or_failed"])

    def test_not_yet_is_pending(self):
        st, _ = stage_of("The component has not yet completed customer qualification.", "QUAL")
        self.assertEqual(st, ["pending"])

    def test_delayed(self):
        st, _ = stage_of("The first production batch has been delayed to the second half of next year.", "PROD")
        self.assertEqual(st, ["delayed"])

    def test_independent_acceptance(self):
        st, _ = stage_of("The system received customer acceptance after the factory acceptance test.", "QUAL")
        self.assertEqual(st, ["independent_acceptance"])

    def test_qualified_by_customer(self):
        st, _ = stage_of("Our sensor module was qualified by a tier-1 automotive customer.", "QUAL")
        self.assertEqual(st, ["independent_acceptance"])

    def test_in_progress(self):
        st, _ = stage_of("Qualification testing of the hardware is underway at two customer sites.", "QUAL")
        self.assertEqual(st, ["pending"])

    def test_unsupported_no_cue(self):
        st, _ = stage_of("First article inspection.", "QUAL")
        self.assertEqual(st, ["unsupported"])

    def test_stage_from_adjacent(self):
        flags, _, _ = detector.scan_text("The engineering samples. These were shipped last week to two customers.")
        q = [f for f in flags if f["family"] == "QUAL"]
        self.assertEqual(q[0]["stage_source"], "adjacent")
        self.assertEqual(q[0]["stage"], "company_reported_complete")

    def test_boilerplate_entirety(self):
        st, _ = stage_of("The foregoing description of the agreement is qualified in its entirety by reference "
                         "to the full text of the agreement, filed as Exhibit 10.1.")
        self.assertEqual(st, [])

    def test_forward_looking_suppressed_but_counted(self):
        st, supp = stage_of("Forward-looking statements include statements about the timing of first production "
                            "at the pilot plant and customer qualification of the product.")
        self.assertEqual(st, [])
        self.assertTrue(any(s["reason"] == "S01_forward_looking_boilerplate" for s in supp))

    def test_financial_non_events(self):
        for t in ["First quarter production revenue increased 12% year over year.",
                  "The annual goodwill impairment test indicated no impairment.",
                  "The notes were offered only to qualified institutional buyers under Rule 144A.",
                  "The participant may defer compensation under the non-qualified plan.",
                  "The Board approved the initial public offering units.",
                  "The Company commissioned an independent study of its compensation practices."]:
            st, _ = stage_of(t)
            self.assertEqual(st, [], t)

    def test_milestone_payment_suppressed(self):
        st, _ = stage_of("The licensee will pay a development milestone payment of $5 million.")
        self.assertEqual(st, [])

    def test_clinical_suppresses_qual_not_prod(self):
        st, _ = stage_of("Topline data from the Phase 2 clinical trial met the primary endpoint in the validation "
                         "cohort.", "QUAL")
        self.assertEqual(st, [])
        st2, _ = stage_of("The Company completed its first GMP batch for clinical supply.", "PROD")
        self.assertEqual(st2, ["company_reported_complete"])

    def test_numeric_table(self):
        st, supp = stage_of("Initial production 2026 2025 1,234 5,678 9,012 3,456 7,890 1,112 1,314 1,516 1,718")
        self.assertEqual(st, [])
        self.assertTrue(any(s["reason"] == "S06_numeric_table" for s in supp))

    def test_complete_vs_pending_nearest(self):
        flags, _, _ = detector.scan_text("The Company successfully completed qualification of its wafer process and "
                                         "expects to begin volume production in the second half of 2027.")
        st = {f["family"]: f["stage"] for f in flags}
        self.assertEqual(st["QUAL"], "company_reported_complete")
        self.assertEqual(st["PROD"], "pending")

    def test_no_anomalies_not_negative(self):
        st, _ = stage_of("The hot-fire test campaign was completed with no anomalies.", "QUAL")
        self.assertEqual(st, ["company_reported_complete"])

    def test_one_flag_per_sentence_family(self):
        flags, _, _ = detector.scan_text("The first production run at the pilot plant was completed.")
        self.assertEqual(len([f for f in flags if f["family"] == "PROD"]), 1)

    def test_markup_and_hidden_xbrl(self):
        html = ("<html><head><title>x</title></head><body><div style='display:none'><ix:header>"
                "first production run qualification test</ix:header></div>"
                "<p>The Company <b>completed</b> its <span>first&nbsp;production</span> run.</p>"
                "<script>var a='qualification test passed';</script><p>Contact: investor relations.</p></body></html>")
        txt = detector.html_to_text(html)
        self.assertNotIn("qualification test", txt)
        self.assertNotIn("var a", txt)
        flags, _, _ = detector.scan_text(txt)
        self.assertEqual([(f["family"], f["stage"]) for f in flags], [("PROD", "company_reported_complete")])

    def test_wrapped_html_source_lines(self):
        txt = detector.html_to_text("<p>The Company today completed its first\nproduction run at the\r\npilot plant.</p>")
        flags, _, _ = detector.scan_text(txt)
        self.assertEqual([(f["family"], f["stage"]) for f in flags], [("PROD", "company_reported_complete")])

    def test_wrapped_plain_text(self):
        txt = detector.plain_to_text("The Company completed qualification testing\nof its module with a\n"
                                     "customer.\n\nSecond paragraph.")
        self.assertEqual(txt.count("\n"), 1)
        flags, _, _ = detector.scan_text(txt)
        self.assertEqual([(f["family"], f["stage"]) for f in flags], [("QUAL", "company_reported_complete")])

    def test_more_non_events(self):
        for t in ["The drug is approved as a first-line therapy for adults.",
                  "The Company regained compliance and closed its compliance program review.",
                  "The Company achieved record production of 12,000 barrels per day last quarter.",
                  "A copy of the press release issued by the Company is attached."]:
            st, _ = stage_of(t)
            self.assertEqual(st, [], t)

    def test_achieved_commercial_production(self):
        st, _ = stage_of("The mine achieved commercial production during the period.", "PROD")
        self.assertEqual(st, ["company_reported_complete"])

    def test_month_may_not_plan(self):
        st, _ = stage_of("In May 2026, the Company began pilot production in 2026 at its plant.", "PROD")
        self.assertEqual(st, ["company_reported_complete"])

    def test_fls_enumeration_suppressed(self):
        st, _ = stage_of("These statements include statements regarding the timing of first production.")
        self.assertEqual(st, [])

    def test_entities_and_quotes(self):
        txt = detector.html_to_text("<p>The Company&#8217;s customer&#160;qualification of the module is "
                                    "complete &amp; it was qualified by the customer.</p>")
        self.assertIn("Company's", txt)
        flags, _, _ = detector.scan_text(txt)
        self.assertEqual(flags[0]["stage"], "independent_acceptance")

    def test_dateline(self):
        d = detector.find_dateline("ANYTOWN, State, Dec. 3, 2026 /Wire/ -- Example announced ...")
        self.assertEqual(d["date"], "20261203")
        self.assertIsNone(detector.find_dateline("x" * 700 + "December 4, 2026"))

    def test_rule_digest_stable(self):
        self.assertEqual(detector.rule_digest(), detector.rule_digest())
        self.assertEqual(len(detector.rule_digest()), 64)


# ------------------------------------------------------------------ index tests
class IndexTests(unittest.TestCase):
    def test_parse_validation_and_order(self):
        rows = [
            f"300|ZETA CORP|8-K|20261204|edgar/data/300/{acc(3)}.txt",
            f"100|ALPHA INC|8-K|20261204|edgar/data/100/{acc(1)}.txt",
            f"200|ALPHA SUB LLC|8-K|20261204|edgar/data/200/{acc(1)}.txt",          # co-filer duplicate
            f"100|ALPHA INC|8-K|20261204|edgar/data/100/{acc(1)}.txt",              # exact duplicate
            f"400|BETA CO|8-K/A|20261204|edgar/data/400/{acc(4)}.txt",              # amendment excluded
            f"500|GAMMA CO|8-K12B|20261204|edgar/data/500/{acc(5)}.txt",
            f"600|DELTA CO|8-K|20261203|edgar/data/600/{acc(6)}.txt",               # wrong date
            f"7X0|BAD CIK|8-K|20261204|edgar/data/700/{acc(7)}.txt",
            f"800|BAD DATE|8-K|20261341|edgar/data/800/{acc(8)}.txt",
            f"900|BAD PATH|8-K|20261204|edgar/data/900/{acc(9)}.htm",
            f"901|MISMATCH|8-K|20261204|edgar/data/902/{acc(10)}.txt",
            "1000|TOO|MANY|FIELDS|20261204|x",
            f"1100|10-Q CO|10-Q|20261204|edgar/data/1100/{acc(11)}.txt",
        ]
        p = runner.parse_index(idx_rows(rows))
        self.assertTrue(p["schema_ok"])
        self.assertEqual([q["accession"] for q in p["queue"]], [acc(1), acc(3)])
        self.assertEqual(p["queue"][0]["ciks"], [100, 200])
        self.assertEqual(p["exact_duplicate_rows"], 1)
        self.assertEqual(p["duplicate_rows_same_accession"], 1)
        self.assertEqual(p["excluded_by_reason"], {"form_not_exact_8-K": 3, "8-K_date_not_target": 1})
        self.assertEqual(p["malformed_by_reason"], {"cik_not_numeric": 1, "bad_date": 1, "bad_path": 1,
                                                    "path_cik_mismatch": 1, "field_count": 1})
        self.assertEqual(p["last_data_received"], "December 4, 2026")

    def test_schema_failure(self):
        p = runner.parse_index(b"CIK|Company|Form|Date\n----------\n1|a|8-K|20261204|x\n")
        self.assertFalse(p["schema_ok"])

    def test_unsupported_size_stops_after_index(self):
        rows = [f"{100+i}|CO {i}|8-K|20261204|edgar/data/{100+i}/{acc(i)}.txt" for i in range(1, 322)]
        clock = FakeClock()
        tr = FakeTransport(clock, {runner.INDEX_PATH: {"status": 200, "body": idx_rows(rows)}})
        with tempfile.TemporaryDirectory() as d:
            rec = runner.run_index(d, tr, clock)
            self.assertEqual(rec["outcome"], "UNSUPPORTED_SIZE")
            self.assertEqual(rec["unique_eligible_accessions"], 321)
            with self.assertRaises(SystemExit):
                runner.run_fetch(d, tr, clock)
            self.assertEqual(len(tr.calls), 1)

    def test_index_denied_stops(self):
        clock = FakeClock()
        tr = FakeTransport(clock, {runner.INDEX_PATH: {"status": 403}})
        with tempfile.TemporaryDirectory() as d:
            rec = runner.run_index(d, tr, clock)
            self.assertEqual(rec["outcome"], "STOPPED_INDEX_UNAVAILABLE")
            self.assertEqual(rec["stop_reason"], "access_refused")
            self.assertFalse(os.path.exists(os.path.join(d, "queue.json")))
            with self.assertRaises(FileExistsError):      # no second index attempt
                runner.run_index(d, tr, clock)

    def test_index_redirect_stops(self):
        clock = FakeClock()
        tr = FakeTransport(clock, {runner.INDEX_PATH: {"status": 301, "detail": "location_host=elsewhere"}})
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(runner.run_index(d, tr, clock)["stop_reason"], "redirect_refused")


# ------------------------------------------------------------------ end-to-end fetch tests
def build_world(n_extra=0, special=None):
    special = special or {}
    rows, routes = [], {}
    bodies = {
        1: sgml(acc(1), 100, "ALPHA INC", PLAIN_8K,
                ex99="<p>ANYTOWN, State, December 4, 2026 -- Alpha Inc. today announced it has completed its first "
                     "production run at its pilot line.</p><p>Forward-looking statements: the qualification of "
                     "the product with customers may not occur.</p>"),
        2: sgml(acc(2), 200, "BRAVO CORP", "<p>Item 5.02 Departure of Directors.</p>"),
        3: sgml(acc(3), 300, "CHARLIE LTD", PLAIN_8K,
                ex99="<p>Dec. 2, 2026 -- Charlie expects to complete customer qualification of its module in the "
                     "first quarter of 2027.</p>",
                extra_docs=("<DOCUMENT>\n<TYPE>EX-99.2\n<SEQUENCE>3\n<FILENAME>deck.pdf\n<TEXT>\n<PDF>\n"
                            "begin 644 deck.pdf\nM1234\nend\n</PDF>\n</TEXT>\n</DOCUMENT>\n<DOCUMENT>\n<TYPE>GRAPHIC\n"
                            "<SEQUENCE>4\n<FILENAME>logo.jpg\n<TEXT>\nbegin 644 logo.jpg\nM1234\nend\n</TEXT>\n"
                            "</DOCUMENT>\n<DOCUMENT>\n<TYPE>EX-10.1\n<SEQUENCE>5\n<FILENAME>ex10.htm\n<TEXT>\n"
                            "<p>The first production run shall occur.</p>\n</TEXT>\n</DOCUMENT>\n")),
        # present-day bleed / date failures
        4: sgml(acc(4), 400, "DELTA HOLDINGS", "<p>The Company began first production at its new plant.</p>",
                change="20261206", accept="20261208090000"),
        5: sgml(acc(5), 500, "ECHO INC", "<p>Echo shipped engineering samples to customers.</p>",
                filed="20261203", accept="20261203180000", subtype="8-K/A"),
        6: sgml(acc(6), 600, "FOXTROT CO", PLAIN_8K, ex99="<p>December 9, 2026 -- First article test completed.</p>"),
        7: sgml(acc(7), 700, "GOLF CO", PLAIN_8K, accept="20261203190000"),
        8: b"<SEC-DOCUMENT>broken\n<DOCUMENT>\n<TYPE>8-K\n<TEXT>\n<p>truncated",
    }
    names = {1: "ALPHA INC", 2: "BRAVO CORP", 3: "CHARLIE LTD", 4: "DELTA HOLDINGS", 5: "ECHO INC",
             6: "FOXTROT CO", 7: "GOLF CORPORATION", 8: "HOTEL CO"}
    for i in range(1, 9):
        rows.append(f"{i*100}|{names[i]}|8-K|20261204|edgar/data/{i*100}/{acc(i)}.txt")
        routes[f"/Archives/edgar/data/{i*100}/{acc(i)}.txt"] = {"status": 200, "body": bodies[i], "enc": "gzip"}
    for j in range(n_extra):
        i = 100 + j
        rows.append(f"{i*100}|EXTRA {j}|8-K|20261204|edgar/data/{i*100}/{acc(i)}.txt")
        routes[f"/Archives/edgar/data/{i*100}/{acc(i)}.txt"] = {
            "status": 200, "body": sgml(acc(i), i * 100, f"EXTRA {j}", "<p>Item 7.01.</p>")}
    for i, spec in special.items():
        routes[f"/Archives/edgar/data/{i*100}/{acc(i)}.txt"] = spec
    routes[runner.INDEX_PATH] = {"status": 200, "body": idx_rows(rows)}
    return routes


def run_world(d, routes):
    clock = FakeClock()
    tr = FakeTransport(clock, routes)
    rec = runner.run_index(d, tr, clock)
    assert rec["outcome"] == "QUEUE_FROZEN", rec
    log = runner.run_fetch(d, tr, clock)
    return clock, tr, log


def jl(d, name):
    with open(os.path.join(d, name), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def js(d, name):
    with open(os.path.join(d, name), encoding="utf-8") as f:
        return json.load(f)


class FetchTests(unittest.TestCase):
    def test_full_run(self):
        with tempfile.TemporaryDirectory() as d:
            clock, tr, log = run_world(d, build_world())
            self.assertEqual(log["outcome"], "COMPLETED")
            self.assertEqual(len(tr.calls), 9)                      # index + 8, one per accession
            gaps = [b[1] - a[1] for a, b in zip(tr.calls[1:], tr.calls[2:])]
            self.assertTrue(all(g >= runner.MIN_START_GAP_S - 1e-9 for g in gaps), gaps)
            cov = js(d, "coverage.json")
            self.assertEqual(cov["fetched_ok"], 8)
            self.assertEqual(cov["parser_errors"], [])
            self.assertIn({"accession": acc(8), "reason": "fetched_but_no_primary_8k_screened"},
                          cov["unscanned_rows"])
            self.assertEqual(cov["documents_by_disposition"].get("pdf_not_decoded"), 1)
            # graphic + ex-10 + 8-K/A-typed primary under an 8-K index row (identity mismatch, not scanned)
            self.assertEqual(cov["documents_by_disposition"].get("not_in_scope_type"), 3)
            self.assertIn({"accession": acc(5), "reason": "fetched_but_no_primary_8k_screened"},
                          cov["unscanned_rows"])
            flags = jl(d, "flags.jsonl")
            fl = {(f["accession"], f["family"]): f for f in flags}
            self.assertEqual(fl[(acc(1), "PROD")]["stage"], "company_reported_complete")
            self.assertNotIn((acc(1), "QUAL"), fl)                   # FLS sentence suppressed
            self.assertEqual(fl[(acc(3), "QUAL")]["stage"], "pending")
            self.assertNotIn((acc(2), "PROD"), fl)
            self.assertFalse(any("ex10" in f["locator"] for f in flags))   # EX-10 never scanned
            ids = {r["accession"]: r for r in jl(d, "identity.jsonl")}
            self.assertIn("header_changed_after_filing", ids[acc(4)]["mismatches"])
            self.assertIn("acceptance_bleed", ids[acc(4)]["mismatches"])
            self.assertIn("filed_date", ids[acc(5)]["mismatches"])
            self.assertIn("submission_type", ids[acc(5)]["mismatches"])
            self.assertEqual(ids[acc(7)]["checks"]["acceptance_vs_filed"], "prior_day_after_hours_carryover")
            self.assertIn("index_name_vs_header", ids[acc(7)]["mismatches"])
            self.assertEqual(ids[acc(1)]["checks"]["public_availability"], "unknown_not_in_source")
            self.assertEqual(ids[acc(8)]["checks"]["accession"], "unknown")
            dl = {r["accession"]: r.get("dateline") for r in jl(d, "documents.jsonl")
                  if r.get("role") == "ex99" and r["disposition"] == "screened"}
            self.assertEqual(dl[acc(1)]["vs_filed"], "same_as_filed")
            self.assertEqual(dl[acc(3)]["vs_filed"], "dateline_precedes_filing")
            self.assertEqual(dl[acc(6)]["vs_filed"], "dateline_after_filing")
            summ = js(d, "flag-summary.json")
            self.assertEqual(summ["flagged_accessions"], len({f["accession"] for f in flags}))
            aud = js(d, "audit-set.json")
            self.assertEqual([r["accession"] for r in aud["rows"]], sorted({f["accession"] for f in flags})[:15])
            for name in os.listdir(d):                              # nothing raw persisted
                with open(os.path.join(d, name), "rb") as f:
                    self.assertNotIn(b"<SEC-HEADER>", f.read())
            with self.assertRaises(FileExistsError):                 # no rerun
                runner.run_fetch(d, tr, clock)

    def test_404_and_oversize_continue(self):
        routes = build_world(special={2: {"status": 404},
                                      3: {"status": 200, "body": b"x" * (runner.DOC_CAP + 10)}})
        with tempfile.TemporaryDirectory() as d:
            _, tr, log = run_world(d, routes)
            self.assertEqual(log["outcome"], "COMPLETED")
            cov = js(d, "coverage.json")
            self.assertEqual(cov["unscanned_by_reason"].get("not_found"), 1)
            self.assertEqual(cov["unscanned_by_reason"].get("oversized"), 1)
            self.assertEqual(cov["gets_attempted"], 8)

    def test_denial_stops_run(self):
        routes = build_world(special={3: {"status": 403}})
        with tempfile.TemporaryDirectory() as d:
            _, tr, log = run_world(d, routes)
            self.assertEqual(log["outcome"], "STOPPED")
            self.assertEqual(log["stop"]["reason"], "access_refused")
            self.assertEqual(len(tr.calls), 1 + 3)                  # no retry, nothing after stop
            cov = js(d, "coverage.json")
            self.assertEqual(cov["unscanned_by_reason"]["run_stopped"], 5)

    def test_rate_limit_redirect_tls_timeout_stop(self):
        for spec, reason in [({"status": 429}, "rate_limited"),
                             ({"status": 302, "detail": "location_host=x"}, "redirect_refused"),
                             ({"status": None, "error": "tls_error"}, "tls_error"),
                             ({"status": None, "error": "timeout"}, "timeout"),
                             ({"status": 500}, "http_500")]:
            with tempfile.TemporaryDirectory() as d:
                _, tr, log = run_world(d, build_world(special={2: spec}))
                self.assertEqual(log["stop"]["reason"], reason)
                self.assertEqual(len(tr.calls), 3)

    def test_total_byte_cap(self):
        # realistic: each response at the 8 MiB per-response cap; 70 of them would exceed 512 MiB
        big = {100 + j: {"status": 200, "body": sgml(acc(100 + j), (100 + j) * 100, "X", PLAIN_8K),
                         "wire": runner.DOC_CAP} for j in range(70)}
        with tempfile.TemporaryDirectory() as d:
            _, tr, log = run_world(d, build_world(n_extra=70, special=big))
            self.assertEqual(log["outcome"], "BUDGET_STOP")
            self.assertEqual(log["stop"]["reason"], "total_byte_cap")
            cov = js(d, "coverage.json")
            self.assertLessEqual(cov["wire_bytes_total"], runner.TOTAL_CAP)

    def test_get_cap_320(self):
        with tempfile.TemporaryDirectory() as d:
            _, tr, log = run_world(d, build_world(n_extra=312))      # exactly 320 accessions
            self.assertEqual(log["outcome"], "COMPLETED")
            self.assertEqual(len(tr.calls), 321)

    def test_queue_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            clock = FakeClock()
            tr = FakeTransport(clock, build_world())
            runner.run_index(d, tr, clock)
            with open(os.path.join(d, "queue.json"), "a", encoding="utf-8") as f:
                f.write(" ")
            with self.assertRaises(SystemExit):
                runner.run_fetch(d, tr, clock)


if __name__ == "__main__":
    unittest.main(verbosity=1)
