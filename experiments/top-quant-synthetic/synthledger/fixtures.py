"""Hand-checkable invented-company fixtures. Every `hand` value is written as the hand calculation, independent of
the ledger code; `got` is what the ledger produced. k = 10 bps placeholder unless stated; no spread unless stated.

All companies, ids, dates and prices are fictitious (ids ZZQ-*, year 9001). Synthetic profits are not evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from .assumptions import Assumptions
from .calendar import FICT_EXCHANGE_TZ, make_calendar
from .data import (CashAcquisition, CashDividend, Filing, MarketData, MembershipEvent, Quote, Split,
                   StockDistribution)
from .ledger import HOLD, Decision, Ledger, apply_caps, plan_rebalance
from .metrics import shadow_score

A, B, C, D, E = "ZZQ-ALFA", "ZZQ-BRAV", "ZZQ-CHAR", "ZZQ-DELT", "ZZQ-ECHO"
PRE = datetime(9001, 1, 1, 12, 0, tzinfo=FICT_EXCHANGE_TZ)  # before session 0: initial membership announced
INVENTED_HOLIDAY = date(9001, 1, 4)


@dataclass(frozen=True)
class Check:
    fixture: str
    label: str
    hand: object
    got: object
    tol: float | None = 1e-12

    @property
    def ok(self) -> bool:
        if self.tol is None:
            return self.hand == self.got
        return isinstance(self.got, (int, float)) and abs(float(self.hand) - float(self.got)) <= self.tol


def at(market_or_cal, s, hh, mm=0, tz=FICT_EXCHANGE_TZ):
    """Timestamp on session s's (fictitious) date at hh:mm exchange time, optionally re-expressed in tz."""
    cal = getattr(market_or_cal, "calendar", market_or_cal)
    local = datetime.combine(date.fromisoformat(cal[s].label), time(hh, mm), FICT_EXCHANGE_TZ)
    return local.astimezone(tz)


def quotes(n, series):
    """series: {sec: [price | ("H", stale_mark) | None, ...]} -> per-session Quote rows."""
    rows = [dict() for _ in range(n)]
    for sec, vals in series.items():
        assert len(vals) == n, sec
        for s, v in enumerate(vals):
            if v is not None:
                rows[s][sec] = Quote(float(v[1]), False) if isinstance(v, tuple) else Quote(float(v))
    return rows


def world(series, members=None, events=(), actions=(), filings=()):
    n = len(next(iter(series.values())))
    cal = make_calendar(n, holidays={INVENTED_HOLIDAY})
    members = list(series) if members is None else members
    ev = [MembershipEvent(s, "ADD", PRE, 0) for s in members] + list(events)
    acts = [a(cal) if callable(a) else a for a in actions]
    evs = [e(cal) if callable(e) else e for e in ev]
    fils = [f(cal) if callable(f) else f for f in filings]
    return MarketData(cal, quotes(n, series), evs, fils, acts)


def schedule(arm, plan):
    """plan: {session: HOLD | (label, {sec: weight})} -> policy(ctx)."""
    def policy(ctx):
        x = plan.get(ctx.t)
        if x is None:
            return None
        if x == HOLD:
            return Decision.hold(arm, ctx.t)
        return Decision.weights(arm, ctx.t, x[0], x[1])
    return policy


def run(market, arm, plan, until, assumptions=None):
    return Ledger(market, arm, assumptions).run(schedule(arm, plan), until)


def events(ledger, kind):
    return [e for e in ledger.events if e["kind"] == kind]


EW50 = ("EW-50", {A: 0.25, B: 0.25})


# ------------------------------------------------------------------------------------------------------------
def f01_entry_full_investment():
    """Start 100% cash (NAV 1 at the start close). EW-100 over A@10, B@20 filled at s1, k = 10 bps.
    Buys 1.0 need 1.0 * 1.001 > cash 1.0, so buys scale by lambda = 1/1.001; fee = k * lambda."""
    m = world({A: [10, 10, 10], B: [20, 20, 20]})
    L = Ledger(m, "P")
    rec = L.submit(Decision.weights("P", 0, "EW-100", {A: 0.5, B: 0.5}))
    day = L.advance()
    fill = events(L, "fill")[0]
    lam = 1 / 1.001
    n = "F01 entry from cash, EW-100"
    return [
        Check(n, "projected fee f-hat at t0 = 0.001*lambda", 0.001 / 1.001, rec["projected_fee_fraction"]),
        Check(n, "buy scale lambda = 1/1.001", lam, fill["buy_scale"]),
        Check(n, "fee = 0.001 * lambda * 1.0", 0.001 * lam, day.fee),
        Check(n, "NAV s1 = 1 - fee", 1 - 0.001 * lam, day.nav),
        Check(n, "shares A = 0.5*lambda/10", 0.5 * lam / 10, L.shares[A]),
        Check(n, "shares B = 0.5*lambda/20", 0.5 * lam / 20, L.shares[B]),
        Check(n, "cash after = 0 (no leverage)", 0.0, L.cash),
        Check(n, "equity exposure = 1", 1.0, day.exposure),
    ]


def f02_drift_rebalance():
    """EW-50 at s0 -> fill s1 @10/10: 0.025 sh each, fee 0.0005, cash 0.4995, NAV 0.9995.
    Drift to A=12, B=8: values 0.30/0.20. SAME label EW-50 at s2 -> fill s3 @12/8:
    target 0.25*0.9995 = 0.249875 each; sell A 0.050125, buy B 0.049875; fee = 0.001*0.1 = 0.0001.
    A naive fee on the change of target weights (0.25 -> 0.25) would be 0. Arm Y sits in cash until s2 and then
    picks the same label: its fee is 0.001*0.5 = 0.0005 (same action label != same trade)."""
    m = world({A: [10, 10, 12, 12], B: [10, 10, 8, 8]})
    X = run(m, "X", {0: EW50, 2: EW50}, 3)
    Y = run(m, "Y", {2: EW50}, 3)
    fill = events(X, "fill")[1]
    n = "F02 fee from own drift, cross-stock"
    return [
        Check(n, "NAV s1 = 1 - 0.0005", 0.9995, X.daily[1].nav),
        Check(n, "NAV s2 (marks 12/8) = 0.30 + 0.20 + 0.4995", 0.9995, X.daily[2].nav),
        Check(n, "f-hat at s2 = 0.0001/0.9995", 0.0001 / 0.9995, X.decisions[1]["projected_fee_fraction"]),
        Check(n, "sold A value = 0.30 - 0.249875", 0.050125, fill["sells"][A]),
        Check(n, "bought B value = 0.249875 - 0.20", 0.049875, fill["buys"][B]),
        Check(n, "fee s3 = 0.001 * (0.050125 + 0.049875)", 0.0001, X.daily[3].fee),
        Check(n, "naive target-change fee (NOT used) = 0", 0.0, 0.001 * abs(0.25 - 0.25) * 2),
        Check(n, "cash s3 = 0.4995 + 0.050125*0.999 - 0.049875*1.001", 0.49965, X.daily[3].cash),
        Check(n, "NAV s3 = 0.9995 - 0.0001", 0.9994, X.daily[3].nav),
        Check(n, "turnover = 0.1/0.9995", 0.1 / 0.9995, fill["turnover"]),
        Check(n, "realized weight A = 0.249875/0.9994", 0.249875 / 0.9994, fill["realized_weights"][A]),
        Check(n, "arm Y same label EW-50 from cash: fee = 0.0005", 0.0005, Y.daily[3].fee),
    ]


def f03_hold_no_fee():
    """As F02 but HOLD at s2: no order, no fee, NAV s3 stays 0.9995 and the drifted weights stay 0.30/0.20."""
    m = world({A: [10, 10, 12, 12], B: [10, 10, 8, 8]})
    H = run(m, "H", {0: EW50, 2: HOLD}, 3)
    n = "F03 HOLD sends no order"
    return [
        Check(n, "f-hat(HOLD) = 0", 0.0, H.decisions[1]["projected_fee_fraction"]),
        Check(n, "fee s3 = 0", 0.0, H.daily[3].fee),
        Check(n, "NAV s3 = 0.9995", 0.9995, H.daily[3].nav),
        Check(n, "A value s3 = 0.025*12 (drifted, not reset)", 0.30, H.shares[A] * 12),
        Check(n, "hold events = 1", 1, len(events(H, "hold")), None),
    ]


def f04_split():
    """A-50 at s0 -> 0.05 sh @10. 2-for-1 split ex s2, raw price 10 -> 5: shares 0.1, value 0.5, NAV unchanged,
    no fee. Total-return series sees 5*2/10 - 1 = 0 at s2."""
    m = world({A: [10, 10, 5, 5]}, actions=[lambda cal: Split(A, at(cal, 0, 12), 2, 2.0)])
    L = run(m, "S", {0: ("A-50", {A: 0.5})}, 3)
    n = "F04 split creates no profit and no fee"
    return [
        Check(n, "shares before split = 0.5/10", 0.05, events(L, "split")[0]["shares_before"]),
        Check(n, "shares after split = 0.05*2", 0.1, L.shares[A]),
        Check(n, "NAV s1 = 0.9995", 0.9995, L.daily[1].nav),
        Check(n, "NAV s2 (after split) = 0.1*5 + 0.4995", 0.9995, L.daily[2].nav),
        Check(n, "fee on split day = 0", 0.0, L.daily[2].fee),
        Check(n, "total fees = entry only 0.0005", 0.0005, L.total_fees),
        Check(n, "total return at s2 = 5*2/10 - 1", 0.0, m.as_of(2).total_returns(A, 1)[0]),
    ]


def _div_world():
    return world({A: [10, 10, 10, 9.6, 9.6, 9.6]},
                 actions=[lambda cal: CashDividend(A, at(cal, 1, 12), 3, 5, 0.4)])


def f05_dividend_once():
    """Dividend 0.40/share, ex s3, pay s5; raw price drops 10 -> 9.6 at ex. Holder of 0.05 sh at close s2:
    receivable 0.02 at s3, cash at s5; NAV unchanged at 0.9995 throughout; counted once, no fee.
    Entitlement = holdings at the close BEFORE ex: selling at the s2 close forfeits it; buying at the s3 close
    (ex day) is not entitled; selling at the s3 close keeps it."""
    m = _div_world()
    K = run(m, "keep", {0: ("A-50", {A: 0.5})}, 5)
    S2 = run(m, "sell-s2", {0: ("A-50", {A: 0.5}), 1: ("CASH", {})}, 5)
    B3 = run(m, "buy-ex", {2: ("A-50", {A: 0.5})}, 5)
    S3 = run(m, "sell-ex", {0: ("A-50", {A: 0.5}), 2: ("CASH", {})}, 5)
    n = "F05 dividend counted once"
    return [
        Check(n, "receivable s3 = 0.05*0.4", 0.02, K.daily[3].receivable),
        Check(n, "NAV s3 = 0.05*9.6 + 0.4995 + 0.02", 0.9995, K.daily[3].nav),
        Check(n, "cash s5 = 0.4995 + 0.02", 0.5195, K.daily[5].cash),
        Check(n, "receivable s5 = 0", 0.0, K.daily[5].receivable),
        Check(n, "NAV s5 = 0.9995 (no double count)", 0.9995, K.daily[5].nav),
        Check(n, "total fees = 0.0005 (no fee on dividend)", 0.0005, K.total_fees),
        Check(n, "sold at s2 close: entitlements", 0, len(events(S2, "dividend_entitlement")), None),
        Check(n, "sold at s2 close: NAV s5 = 0.9995 - 0.0005", 0.999, S2.daily[5].nav),
        Check(n, "bought at ex-day close: entitlements", 0, len(events(B3, "dividend_entitlement")), None),
        Check(n, "sold at ex-day close: NAV s5 = 0.4995 + 0.48*0.999 + 0.02", 0.4995 + 0.48 * 0.999 + 0.02,
              S3.daily[5].nav),
    ]


def f06_mandatory_exit_once():
    """B exit announced s1 12:00, effective s3. Both arms hold 0.025 A + 0.025 B (@10) and cash 0.4995.
    HOLD arm: compulsory sale of B at the s3 close, fee 0.001*0.25 = 0.00025, charged once.
    Rebalancing arm (target A-50 decided at s2, B no longer eligible): the same compulsory sale first, then the
    fill buys A 0.499625 - 0.25 = 0.249625 with fee 0.000249625. B is never traded twice."""
    m = world({A: [10] * 5, B: [10] * 5}, events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 3)])
    H = run(m, "H", {0: EW50, 2: HOLD}, 4)
    R = run(m, "R", {0: EW50, 2: ("A-50", {A: 0.5})}, 4)
    n = "F06 mandatory exit, exactly once"
    return [
        Check(n, "eligible at s2 for fill s3", A, ",".join(sorted(m.as_of(2).eligible_for_next_fill())), None),
        Check(n, "HOLD: compulsory sales", 1, len(events(H, "compulsory_sale")), None),
        Check(n, "HOLD: compulsory fee s3 = 0.001*0.25", 0.00025, H.daily[3].compulsory_fee),
        Check(n, "HOLD: NAV s3 = 0.9995 - 0.00025", 0.99925, H.daily[3].nav),
        Check(n, "HOLD: fee s4 = 0 (not re-charged)", 0.0, H.daily[4].fee),
        # Projection: the known exit of B becomes cash NET of its fee (0.25*0.999), so projected NAV 0.99925 and
        # the A buy 0.5*0.99925 - 0.25 = 0.249625; the exit's own fee is common and not part of f-hat.
        Check(n, "R: f-hat at s2 = 0.000249625/0.99925 (exit common, net, excluded)", 0.000249625 / 0.99925,
              R.decisions[1]["projected_fee_fraction"]),
        Check(n, "R: f-hat = realized fill fee / pre-fill NAV (flat prices)", events(R, "fill")[1]["fee"] /
              events(R, "fill")[1]["nav_before"], R.decisions[1]["projected_fee_fraction"]),
        Check(n, "R: compulsory sales", 1, len(events(R, "compulsory_sale")), None),
        Check(n, "R: fill buys A = 0.5*0.99925 - 0.25", 0.249625, events(R, "fill")[1]["buys"][A]),
        Check(n, "R: fee s3 = 0.00025 + 0.000249625", 0.000499625, R.daily[3].fee),
        Check(n, "R: NAV s3 = 0.99925 - 0.000249625", 0.999000375, R.daily[3].nav),
    ]


def f07_future_addition():
    """D addition announced s1 12:00, effective s4. Unknown at s0; known but not eligible for fills at s1..s3;
    eligible for the fill at s4 (decision at the s3 close)."""
    m = world({A: [10] * 6, D: [10] * 6}, members=[A],
              events=[lambda cal: MembershipEvent(D, "ADD", at(cal, 1, 12), 4)])
    L = run(m, "F", {3: ("AD-50", {A: 0.25, D: 0.25})}, 4)
    n = "F07 future constituent cannot enter early"
    elig = lambda t: ",".join(sorted(m.as_of(t).eligible_for_next_fill()))
    return [
        Check(n, "announcements known at s0", 1, len(m.as_of(0).announced_membership()), None),
        Check(n, "eligible for fill s3 (decided s2)", A, elig(2), None),
        Check(n, "eligible for fill s4 (decided s3)", f"{A},{D}", elig(3), None),
        Check(n, "NAV s4 = 1 - 0.001*0.5", 0.9995, L.daily[4].nav),
        Check(n, "D shares = 0.25/10", 0.025, L.shares[D]),
    ]


def f08_surprise_exit_after_decision():
    """EW-50 decided at the s0 close; B's exit is announced at s1 10:00 (after the decision), effective s1.
    At the fill B is not a member: its 0.25 stays in cash (no reselection into A). Buy A 0.25, fee 0.00025."""
    m = world({A: [10] * 3, B: [10] * 3}, events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 10), 1)])
    L = run(m, "Z", {0: EW50}, 1)
    fill = events(L, "fill")[0]
    n = "F08 surprise exit between decision and fill"
    return [
        Check(n, "dropped target weight B", 0.25, fill["dropped"][B]),
        Check(n, "fee = 0.001*0.25", 0.00025, L.daily[1].fee),
        Check(n, "NAV s1 = 1 - 0.00025", 0.99975, L.daily[1].nav),
        Check(n, "cash s1 = 1 - 0.25*1.001", 0.74975, L.daily[1].cash),
    ]


def f09_halt_at_fill():
    """Ledger: hold 0.025 A + 0.025 B, cash 0.4995 (NAV 0.9995). EW-100 decided at s2; B halted at s3 (mark 10).
    B frozen (phi = 0.25/0.9995); remaining target (A 0.5 + cash 0) scale = min(1, (1-phi)/0.5) = 1, so A goes to
    0.5*0.9995 = 0.49975 (buy 0.24975, fee 0.00024975); B's unfilled 0.25 stays cash.
    Pure plan: B 0.06 sh @10 halted (phi 0.6), cash 0.4, target A 0.3 / B 0.2: scale = min(1, 0.4/0.8) = 0.5,
    buy A 0.15, fee 0.00015, cash 0.4 - 0.15015 = 0.24985."""
    m = world({A: [10] * 4, B: [10, 10, 10, ("H", 10)]})
    L = run(m, "H", {0: EW50, 2: ("EW-100", {A: 0.5, B: 0.5})}, 3)
    fill = events(L, "fill")[1]
    p = plan_rebalance({B: 0.06}, 0.4, 0.0, {A: Quote(10.0), B: Quote(10.0, False)}, ((A, 0.3), (B, 0.2)),
                       {A, B}, 0.001, 0.0)
    n = "F09 halted name at the fill"
    return [
        Check(n, "frozen", B, ",".join(fill["frozen"]), None),
        Check(n, "halt scale = 1", 1.0, fill["halt_scale"]),
        Check(n, "buy A = 0.49975 - 0.25", 0.24975, fill["buys"][A]),
        Check(n, "fee = 0.001*0.24975", 0.00024975, L.daily[3].fee),
        Check(n, "B shares unchanged", 0.025, L.shares[B]),
        Check(n, "cash = 0.4995 - 0.24975*1.001", 0.24950025, L.daily[3].cash),
        Check(n, "NAV s3 = 0.9995 - 0.00024975", 0.99925025, L.daily[3].nav),
        Check(n, "plan: halt scale = 0.4/0.8", 0.5, p.halt_scale),
        Check(n, "plan: buy A = 0.3*0.5*1.0", 0.15, p.buys[A]),
        Check(n, "plan: fee = 0.00015", 0.00015, p.fee),
        Check(n, "plan: cash = 0.4 - 0.15*1.001", 0.24985, p.cash_after),
    ]


def f10_halted_mandatory_exit():
    """B exit effective s2 but B halted at s2-s3 (stale mark 10): compulsory sale deferred, B still marked.
    First tradable close s4 @8: sell 0.025*8 = 0.2, fee 0.0002, once."""
    m = world({A: [10] * 5, B: [10, 10, ("H", 10), ("H", 10), 8]},
              events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 2)])
    L = run(m, "H", {0: EW50}, 4)
    n = "F10 mandatory exit while halted"
    return [
        Check(n, "deferred events (s2, s3)", 2, len(events(L, "compulsory_sale_deferred")), None),
        Check(n, "NAV s3 (B at stale mark) = 0.9995", 0.9995, L.daily[3].nav),
        Check(n, "compulsory sales", 1, len(events(L, "compulsory_sale")), None),
        Check(n, "fee s4 = 0.001*0.2", 0.0002, L.daily[4].fee),
        Check(n, "cash s4 = 0.4995 + 0.2*0.999", 0.6993, L.daily[4].cash),
        Check(n, "NAV s4 = 0.25 + 0.6993", 0.9493, L.daily[4].nav),
    ]


def f11_filings_as_first_published():
    """Exchange sessions 09:00-17:30 FICT+01. X1 released 11:45 at UTC-05 on s1 (= 17:45 FICT, after the close):
    first full session s2 -> usable at the s2 close, not s1. X2 released 07:55 UTC on s3 (= 08:55 FICT, before the
    open) -> usable at the s3 close. X3 released 09:01 FICT on s3 (intraday) -> s4. Restatement of X1 released s3
    (leverage 9.0) is never served: the s5 view still shows the first-published 2.0."""
    utc_m5 = timezone(timedelta(hours=-5))
    fl = [
        lambda cal: Filing(A, date(9000, 12, 31), 0, at(cal, 1, 17, 45, utc_m5), (("leverage", 2.0),)),
        lambda cal: Filing(A, date(9000, 12, 31), 1, at(cal, 3, 12), (("leverage", 9.0),)),
        lambda cal: Filing(A, date(9000, 9, 30), 0, at(cal, 3, 8, 55, timezone.utc), (("leverage", 3.0),)),
        lambda cal: Filing(A, date(9000, 6, 30), 0, at(cal, 3, 9, 1), (("leverage", 4.0),)),
    ]
    m = world({A: [10] * 6}, filings=fl)
    count = lambda t: len(m.as_of(t).filings(A))
    lev = lambda t: [dict(f.values)["leverage"] for f in m.as_of(t).filings(A) if f.period_end == date(9000, 12, 31)]
    n = "F11 filings: release time, timezone, first-published"
    return [
        Check(n, "X1 release wall clock in UTC-05", "11:45 -0500", m.filings[0].release_ts.strftime("%H:%M %z"), None),
        Check(n, "usable at s1 close", 0, count(1), None),
        Check(n, "usable at s2 close (X1)", 1, count(2), None),
        Check(n, "usable at s3 close (X1, X2)", 2, count(3), None),
        Check(n, "usable at s4 close (X1, X2, X3)", 3, count(4), None),
        Check(n, "leverage for 9000-12-31 at s5 (restatement ignored)", 2.0, lev(5)[0]),
        Check(n, "leverage for 9000-12-31 at s2 (decision-time value)", 2.0, lev(2)[0]),
    ]


def f12_shadow_score():
    """All-cash NAV [1,1,1,1]: zero denominator -> undefined. A 100%-invested book on a flat price with k = 0 is
    ALSO undefined (zero denominator, not 'cash'). NAV [1, 1.01, 0.99, 1.02]: 0.02 / sample stdev of returns."""
    m = world({A: [10] * 4})
    cash = run(m, "cash", {}, 3)
    flat = run(m, "flat", {0: ("A-100", {A: 1.0})}, 3, Assumptions(fee_rate=0.0))
    r = [1.01 - 1, 0.99 / 1.01 - 1, 1.02 / 0.99 - 1]
    mu = sum(r) / 3
    hand = 0.02 / math.sqrt(sum((x - mu) ** 2 for x in r) / 2)
    s_cash, s_flat = shadow_score([d.nav for d in cash.daily]), shadow_score([d.nav for d in flat.daily])
    n = "F12 unofficial shadow score"
    return [
        Check(n, "all-cash: undefined", None, s_cash.value, None),
        Check(n, "100% invested, flat NAV: undefined", None, s_flat.value, None),
        Check(n, "flat invested exposure = 1", 1.0, flat.daily[3].exposure),
        Check(n, "NAV [1,1.01,0.99,1.02]", hand, shadow_score([1, 1.01, 0.99, 1.02]).value, 1e-12),
    ]


def f13_terminal_no_phantom_fee():
    """F02 arm X marked at s3: terminal NAV = last mark 0.9994; total fees stay 0.0006; no liquidation."""
    m = world({A: [10, 10, 12, 12], B: [10, 10, 8, 8]})
    X = run(m, "X", {0: EW50, 2: EW50}, 3)
    before = X.total_fees
    term = X.finish()
    n = "F13 terminal mark, no phantom fee"
    return [
        Check(n, "terminal NAV = 0.9994", 0.9994, term["terminal_nav"]),
        Check(n, "fees before = after = 0.0005 + 0.0001", 0.0006, term["total_fees"]),
        Check(n, "fees unchanged by finish", before, X.total_fees),
        Check(n, "liquidated", False, term["liquidated"], None),
    ]


def f14_caps():
    """Cap 0.40: {A .6, B .3, C .1} -> A .4, excess .2 pro rata to B/C (+.15/+.05) -> B .45 over -> B .4, excess
    .05 to C -> C .2. {A .5, B .5} -> both capped at .4, no uncapped room -> 0.2 held as cash."""
    w1 = apply_caps({A: 0.6, B: 0.3, C: 0.1}, 0.4)
    w2 = apply_caps({A: 0.5, B: 0.5}, 0.4)
    n = "F14 caps and cash fallback"
    return [
        Check(n, "A", 0.4, w1[A]), Check(n, "B", 0.4, w1[B]), Check(n, "C", 0.2, w1[C]),
        Check(n, "fallback cash = 1 - 0.8", 0.2, 1 - sum(w2.values())),
    ]


def f15_distribution_of_non_member():
    """A-50 -> 0.05 A. Ex s2: 0.5 E per A (E not a member) and A drops 10 -> 8 (E @4). E 0.025 sh = 0.1 sold
    compulsorily at the s2 close: fee 0.0001; NAV s2 = 0.4 + 0.4995 + 0.0999 = 0.9994."""
    m = world({A: [10, 10, 8, 8], E: [None, None, 4, 4]}, members=[A],
              actions=[lambda cal: StockDistribution(A, at(cal, 0, 12), 2, E, 0.5)])
    L = run(m, "D", {0: ("A-50", {A: 0.5})}, 3)
    n = "F15 distributed non-member sold at next close"
    return [
        Check(n, "compulsory sales", 1, len(events(L, "compulsory_sale")), None),
        Check(n, "fee s2 = 0.001*0.1", 0.0001, L.daily[2].fee),
        Check(n, "NAV s2 = 0.9994", 0.9994, L.daily[2].nav),
        Check(n, "total return of A at s2 = (8 + 0.5*4)/10 - 1", 0.0, m.as_of(2).total_returns(A, 1)[0]),
    ]


def f16_cash_acquisition():
    """B acquired for 12/share cash, effective s3 (with index exit), paid s4. 0.025 B -> receivable 0.3, no fee,
    no compulsory sale; NAV s3 = 0.25 + 0.4995 + 0.3 = 1.0495; s4 cash 0.7995."""
    m = world({A: [10] * 5, B: [10, 10, 12, 12, 12]},
              events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 3)],
              actions=[lambda cal: CashAcquisition(B, at(cal, 1, 12), 3, 4, 12.0)])
    L = run(m, "Q", {0: EW50}, 4)
    n = "F16 cash acquisition"
    return [
        Check(n, "compulsory sales", 0, len(events(L, "compulsory_sale")), None),
        Check(n, "fee s3 = 0", 0.0, L.daily[3].fee),
        Check(n, "receivable s3 = 0.025*12", 0.3, L.daily[3].receivable),
        Check(n, "NAV s3 = 1.0495", 1.0495, L.daily[3].nav),
        Check(n, "cash s4 = 0.4995 + 0.3", 0.7995, L.daily[4].cash),
    ]


def f17_receivable_limits_buys():
    """F05 holder (0.05 A, cash 0.4995, receivable 0.02 until s5) targets A-100 at s3, fill s4 @9.6.
    NAV 0.9995; buy 0.9995 - 0.48 = 0.5195 needs 0.5195*1.001 > cash 0.4995 -> lambda = 0.4995/(0.5195*1.001).
    Bought 0.4995/1.001; fee 0.001*0.4995/1.001; the receivable cannot be spent before it is paid."""
    m = _div_world()
    L = run(m, "R", {0: ("A-50", {A: 0.5}), 3: ("A-100", {A: 1.0})}, 4)
    fill = events(L, "fill")[1]
    n = "F17 receivable is NAV but not spendable"
    return [
        Check(n, "buy scale", 0.4995 / (0.5195 * 1.001), fill["buy_scale"]),
        Check(n, "bought = 0.4995/1.001", 0.4995 / 1.001, fill["buys"][A]),
        Check(n, "fee = 0.001*0.4995/1.001", 0.001 * 0.4995 / 1.001, L.daily[4].fee),
        Check(n, "cash s4 = 0", 0.0, L.daily[4].cash),
        Check(n, "NAV s4 = 0.9995 - fee", 0.9995 - 0.001 * 0.4995 / 1.001, L.daily[4].nav),
    ]


def f18_spread_placeholder():
    """F01 with a separate placeholder half-spread h = 5 bps: need = 1.0005*1.001 per unit -> lambda =
    1/1.0015005; spread cost = 0.0005*lambda, fee = 0.001*1.0005*lambda; NAV = 1 - 0.0015005*lambda = lambda."""
    m = world({A: [10, 10, 10], B: [20, 20, 20]})
    L = run(m, "P", {0: ("EW-100", {A: 0.5, B: 0.5})}, 1, Assumptions(half_spread=0.0005))
    lam = 1 / 1.0015005
    n = "F18 placeholder spread, separate from k"
    return [
        Check(n, "spread cost = 0.0005*lambda", 0.0005 * lam, L.daily[1].spread_cost),
        Check(n, "fee = 0.001*1.0005*lambda", 0.001 * 1.0005 * lam, L.daily[1].fee),
        Check(n, "NAV s1 = lambda", lam, L.daily[1].nav),
    ]


def f19_no_reselection_after_shock():
    """Two worlds identical through s1 but A jumps 10 -> 20 at s2. A policy deciding at the s1 close from the
    view produces the identical, hashed decision; only the fill quantities differ (0.25/10 vs 0.25/20 shares)."""
    def ew_from_view(ctx):
        if ctx.t != 1:
            return None
        names = sorted(ctx.eligible_next)
        return Decision.weights(ctx.arm, 1, "EW-50", {s: 0.5 / len(names) for s in names})
    m1 = world({A: [10, 10, 10], B: [10, 10, 10]})
    m2 = world({A: [10, 10, 20], B: [10, 10, 10]})
    L1 = Ledger(m1, "P").run(ew_from_view, 2)
    L2 = Ledger(m2, "P").run(ew_from_view, 2)
    n = "F19 decision fixed at t, no reselection at t+1"
    return [
        Check(n, "decision sha256 identical", L1.decisions[0]["sha256"], L2.decisions[0]["sha256"], None),
        Check(n, "A shares world 1 = 0.25/10", 0.025, L1.shares[A]),
        Check(n, "A shares world 2 = 0.25/20", 0.0125, L2.shares[A]),
    ]


def f20_unquoted_addition_projection():
    """D's addition is announced s0 12:00, effective s2; D has no quote before s2. From cash 1.0, D-50 decided at
    s1 (fill s2 @20). The t=1 projection must not cost D at zero: it buys by target value, 0.5 (no price needed),
    fee 0.001*0.5 = 0.0005, f-hat 0.0005/1.0, identical to an A-50 target. Realized fill: buys 0.5, fee 0.0005."""
    m = world({A: [10] * 4, D: [None, None, 20, 20]}, members=[A],
              events=[lambda cal: MembershipEvent(D, "ADD", at(cal, 0, 12), 2)])
    L = run(m, "N", {1: ("D-50", {D: 0.5})}, 3)
    LA = run(m, "N", {1: ("A-50", {A: 0.5})}, 3)
    fill = events(L, "fill")[0]
    n = "F20 preannounced addition, no quote at t"
    return [
        Check(n, "D eligible at s1 for fill s2", f"{A},{D}", ",".join(sorted(m.as_of(1).eligible_for_next_fill())),
              None),
        Check(n, "projected by notional", [D], L.decisions[0]["projected_unquoted_notional"], None),
        Check(n, "f-hat = 0.0005/1.0 (not 0)", 0.0005, L.decisions[0]["projected_fee_fraction"]),
        Check(n, "f-hat equals A-50's", LA.decisions[0]["projected_fee_fraction"],
              L.decisions[0]["projected_fee_fraction"]),
        Check(n, "fill buys D 0.5 at 20", 0.5, fill["buys"][D]),
        Check(n, "D shares = 0.5/20", 0.025, L.shares[D]),
        Check(n, "fee s2 = 0.0005 = f-hat * NAV", 0.0005, L.daily[2].fee),
    ]


def f21_consideration_not_spendable():
    """EW-50 holder (0.025 A, 0.025 B @10, cash 0.4995). B cash-acquired at 12/share effective s3 (with exit),
    announced s1. A-100 decided at s2, fill s3. The consideration 0.3 is a receivable:
    - paid s5 (after the fill): not spendable. Projected NAV 0.25 + 0.4995 + 0.3 = 1.0495, buy 0.7995 is cash-limited:
      bought 0.4995/1.001, fee 0.001*0.4995/1.001, f-hat = fee/1.0495 (the old gross-cash projection said 0.7495/1.001).
    - paid s3 (at the fill): cash 0.7995 is spendable; bought 0.7995/1.001, fee 0.001*0.7995/1.001."""
    def case(pay):
        m = world({A: [10] * 6, B: [10] * 6},
                  events=[lambda cal: MembershipEvent(B, "EXIT", at(cal, 1, 12), 3)],
                  actions=[lambda cal: CashAcquisition(B, at(cal, 1, 12), 3, pay, 12.0)])
        return run(m, "C", {0: EW50, 2: ("A-100", {A: 1.0})}, 3)
    late, now = case(5), case(3)
    fl, fn = events(late, "fill")[1], events(now, "fill")[1]
    n = "F21 compulsory consideration is NAV, spendable only when paid"
    return [
        Check(n, "late: f-hat = 0.001*0.4995/1.001/1.0495", 0.001 * 0.4995 / 1.001 / 1.0495,
              late.decisions[1]["projected_fee_fraction"]),
        Check(n, "late: bought = 0.4995/1.001", 0.4995 / 1.001, fl["buys"][A]),
        Check(n, "late: f-hat = realized fee / pre-fill NAV", fl["fee"] / fl["nav_before"],
              late.decisions[1]["projected_fee_fraction"]),
        Check(n, "late: receivable s3 = 0.3", 0.3, late.daily[3].receivable),
        Check(n, "late: cash s3 = 0", 0.0, late.daily[3].cash),
        Check(n, "now: f-hat = 0.001*0.7995/1.001/1.0495", 0.001 * 0.7995 / 1.001 / 1.0495,
              now.decisions[1]["projected_fee_fraction"]),
        Check(n, "now: bought = 0.7995/1.001", 0.7995 / 1.001, fn["buys"][A]),
        Check(n, "now: fees s3 = 0.001*0.7995/1.001 (no fee on consideration)", 0.001 * 0.7995 / 1.001,
              now.daily[3].fee),
    ]


FIXTURES = [f01_entry_full_investment, f02_drift_rebalance, f03_hold_no_fee, f04_split, f05_dividend_once,
            f06_mandatory_exit_once, f07_future_addition, f08_surprise_exit_after_decision, f09_halt_at_fill,
            f10_halted_mandatory_exit, f11_filings_as_first_published, f12_shadow_score, f13_terminal_no_phantom_fee,
            f14_caps, f15_distribution_of_non_member, f16_cash_acquisition, f17_receivable_limits_buys,
            f18_spread_placeholder, f19_no_reselection_after_shock, f20_unquoted_addition_projection,
            f21_consideration_not_spendable]


def all_checks():
    return [c for f in FIXTURES for c in f()]
