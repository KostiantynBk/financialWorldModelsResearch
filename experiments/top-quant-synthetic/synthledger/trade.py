"""Pure trade arithmetic shared by the real fill (prices at t+1) and the t-only fee quote (prices at t)."""
from __future__ import annotations

from dataclasses import dataclass

from .errors import LedgerError


@dataclass(frozen=True)
class Plan:
    nav: float  # NAV before the trade (positions + cash + receivables)
    halt_scale: float  # factor applied to the tradable part of the target (<= 1)
    frozen: tuple  # halted names: shares kept, no trade
    dropped: dict  # target weight left in cash because the name is not a member at the fill
    sells: dict  # security -> value sold, at marks
    buys: dict  # security -> value bought, at marks (after buy scaling)
    buy_scale: float  # < 1 when cash cannot cover all buys plus their fees
    traded_value: float  # equity traded at execution prices
    fee: float
    spread_cost: float
    cash_after: float
    shares_after: dict
    notional: dict  # projection only: eligible names with no quote at t, bought by target value (no price)

    @property
    def cost(self) -> float:
        return self.fee + self.spread_cost

    @property
    def turnover(self) -> float:
        return (sum(self.sells.values()) + sum(self.buys.values())) / self.nav


def plan_rebalance(shares, cash, receivable, quotes, target, eligible, fee_rate, half_spread, dust=1e-12,
                   unquoted_notional=False) -> Plan:
    """Pure trade arithmetic, used for the real fill (prices at t+1) and the t-known projection (prices at t).

    The real fill drops target names without a quote (unquoted_notional=False). The projection instead buys an
    eligible name that has no quote at t (e.g. a preannounced addition first quoted at t+1) by its target value:
    fees and spread depend only on the traded value, so no price is invented. Such names are assumed tradable."""
    for sec in shares:
        if sec not in quotes:
            raise LedgerError(f"no mark for held {sec}")
    values = {sec: q * quotes[sec].price for sec, q in shares.items()}
    nav = sum(values.values()) + cash + receivable
    if not nav > 0:
        raise LedgerError(f"non-positive NAV {nav}")
    tgt, dropped, unquoted = {}, {}, set()
    for sec, w in target:
        if w == 0:
            continue
        if sec in eligible and sec in quotes:
            tgt[sec] = w
        elif sec in eligible and unquoted_notional:
            tgt[sec] = w
            unquoted.add(sec)
        else:
            dropped[sec] = w  # stays in cash: no reselection at the fill
    names = sorted(set(shares) | set(tgt))
    frozen = tuple(sec for sec in names if sec not in unquoted and not quotes[sec].tradable)
    phi = sum(values.get(sec, 0.0) for sec in frozen) / nav
    rest = 1.0 - sum(tgt.get(sec, 0.0) for sec in frozen)
    halt_scale = min(1.0, max(0.0, 1.0 - phi) / rest) if rest > dust else 0.0

    desired, sells, buys = {}, {}, {}
    for sec in names:
        if sec in frozen:
            continue
        d = desired[sec] = tgt.get(sec, 0.0) * halt_scale * nav
        v = values.get(sec, 0.0)
        if v - d > dust * nav:
            sells[sec] = v - d
        elif d - v > dust * nav:
            buys[sec] = d - v

    k, h = fee_rate, half_spread
    gross_sell = sum(sells.values())
    cash1 = cash + gross_sell * (1 - h) * (1 - k)
    need = sum(buys.values()) * (1 + h) * (1 + k)
    buy_scale = 1.0 if need <= cash1 else cash1 / need
    buys = {sec: buy_scale * y for sec, y in buys.items()}
    gross_buy = sum(buys.values())

    new, notional = dict(shares), {}
    for sec, x in sells.items():
        if desired[sec] == 0.0:
            del new[sec]
        else:
            new[sec] = shares[sec] - x / quotes[sec].price
    for sec, y in buys.items():
        if sec in unquoted:
            notional[sec] = y
        else:
            new[sec] = new.get(sec, 0.0) + y / quotes[sec].price
    traded = gross_sell * (1 - h) + gross_buy * (1 + h)
    fee = k * traded
    spread = h * (gross_sell + gross_buy)
    cash_after = cash1 - gross_buy * (1 + h) * (1 + k)
    if cash_after < -dust * nav:
        raise LedgerError("buys would require leverage")
    cash_after = max(cash_after, 0.0)
    nav_after = (sum(q * quotes[sec].price for sec, q in new.items()) + sum(notional.values()) + cash_after
                 + receivable)
    if abs(nav_after - (nav - fee - spread)) > 1e-9 * nav:
        raise LedgerError("internal accounting mismatch (not self-financing)")
    return Plan(nav, halt_scale, frozen, dropped, sells, buys, buy_scale, traded, fee, spread, cash_after, new,
                notional)


def prefill_state(holdings, cash, receivable_schedule, fill_session, quotes_t, known_out, acquisitions,
                  fee_rate, half_spread, cash_rate=0.0):
    """t-known state just before the next fill, valued at t marks, in the ledger's own order:
    cash interest; receivables due by the fill session become cash; held names cash-acquired at the fill session
    leave for consideration (a receivable, cash only if paid that session); other known compulsory sales of
    names tradable at t become cash NET of their fee and spread. Only cash is spendable for buys; receivables
    paid later are not. Ex-date entitlements at the fill session are not projected: their value stays in the
    cum price at t (labeled approximation). Returns (shares, spendable_cash, later_receivable)."""
    shares, cash, later = dict(holdings), cash * (1 + cash_rate), 0.0
    for pay, amount in receivable_schedule:
        if pay <= fill_session:
            cash += amount
        else:
            later += amount
    for sec, per_share, pay in sorted(acquisitions):
        if sec in shares:
            value = shares.pop(sec) * per_share
            if pay <= fill_session:
                cash += value
            else:
                later += value
    for sec in sorted(known_out):
        if sec in shares and quotes_t[sec].tradable:
            cash += shares.pop(sec) * quotes_t[sec].price * (1 - half_spread) * (1 - fee_rate)
    return shares, cash, later


def project_plan(prefill, quotes_t, eligible_next, target, fee_rate, half_spread, dust=1e-12):
    """Projected fill of `target` from a t-known prefill state at t prices (None for HOLD). Compulsory sales and
    their costs are common to every action and are not part of the projected cost."""
    if target is None:
        return None
    shares, cash, later = prefill
    return plan_rebalance(shares, cash, later, quotes_t, target, eligible_next, fee_rate, half_spread, dust,
                          unquoted_notional=True)


def projected_cost_fraction(prefill, quotes_t, eligible_next, target, fee_rate, half_spread, dust=1e-12) -> float:
    """f-hat: projected fee + spread of the policy's own trade as a fraction of projected NAV."""
    plan = project_plan(prefill, quotes_t, eligible_next, target, fee_rate, half_spread, dust)
    return 0.0 if plan is None else plan.cost / plan.nav
