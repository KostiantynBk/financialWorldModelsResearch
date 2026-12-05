"""Independent price-priority matcher in integer cents (validation of the truth formula).

Does not import market.py. Walks ask levels ascending, takes min(remaining, available)
at each level whose price is <= the limit; the remainder of the IOC order cancels.
"""

def match_ioc_buy(levels_cents_qty, limit_cents: int, order_qty: int):
    """levels_cents_qty: iterable of (price_cents, shares). Returns (filled_shares, paid_cents)."""
    remaining = int(order_qty)
    filled = 0
    paid_cents = 0
    for price_cents, shares in sorted(levels_cents_qty):
        if price_cents > limit_cents or remaining == 0:
            break
        take = min(remaining, int(shares))
        filled += take
        paid_cents += take * int(price_cents)
        remaining -= take
    return filled, paid_cents


def two_level_fill(L: int, T: int, high: bool):
    book = [(5000, int(L)), (5001, int(T) - int(L))]
    limit = 5001 if high else 5000
    return match_ioc_buy(book, limit, 100)
