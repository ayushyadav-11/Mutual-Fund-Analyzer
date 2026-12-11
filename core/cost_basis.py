"""
Opening-balance handling and "invested" calculation.

A CAS only lists transactions inside its statement period. Units held before
the period starts appear only as an opening balance, with no purchase cost.
Ignoring them makes "invested" too low (often negative) while current value
still counts those units.

We treat the opening balance as if it were bought on the statement start date,
at the NAV just before that date. Invested, gain and XIRR are therefore
measured for the statement period only, not since the first-ever investment.
"""
from datetime import date, datetime, timedelta
from typing import Optional

INFLOW_TYPES = ("BUY", "SIP", "SWITCH_IN", "DIVR")
OUTFLOW_TYPES = ("SELL", "SWITCH_OUT")

_DATE_FORMATS = ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d-%B-%Y")


def parse_date(value) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not value:
        return None
    s = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def derive_opening_units(holding: dict) -> float:
    """Closing units minus the net units moved inside the period."""
    net = sum(float(t.get("units") or 0) for t in holding.get("transactions", []))
    units = float(holding.get("units") or 0) - net
    return units if units > 0.001 else 0.0


def _nav_before(series, cutoff: date) -> Optional[float]:
    """Latest NAV dated strictly before `cutoff`. Series items: {date, nav}."""
    best_d, best_nav = None, None
    for item in series or []:
        d = parse_date(item.get("date"))
        nav = item.get("nav")
        if d is None or nav in (None, "") or d >= cutoff:
            continue
        if best_d is None or d > best_d:
            best_d, best_nav = d, float(nav)
    # Ignore stale values (e.g. monthly series with gaps)
    if best_d is not None and (cutoff - best_d) > timedelta(days=45):
        return None
    return best_nav


def compute_opening(holding: dict, period_from: Optional[date], daily_navs=None) -> dict:
    """Return {units, nav, value, date, source} for the holding's opening balance."""
    units = holding.get("opening_units")
    if units is None:
        units = derive_opening_units(holding)
    units = float(units or 0)
    open_date = period_from.isoformat() if period_from else None

    if units <= 0.001 or period_from is None:
        return {"units": 0.0, "nav": None, "value": 0.0, "date": open_date, "source": None}

    nav, source = None, None
    if daily_navs:
        nav = _nav_before(daily_navs, period_from)
        source = "nav_history" if nav is not None else None
    if nav is None and holding.get("historical_nav_series"):
        nav = _nav_before(holding["historical_nav_series"], period_from)
        source = "nav_history_monthly" if nav is not None else None
    if nav is None:
        # Fall back to the earliest NAV seen inside the period
        dated = [(t["date"], t["nav"]) for t in holding.get("transactions", [])
                 if t.get("date") and t.get("nav")]
        if dated:
            nav = float(min(dated)[1])
            source = "first_transaction"
    if nav is None:
        nav = holding.get("live_nav")
        source = "current_nav" if nav is not None else None

    value = units * float(nav) if nav is not None else 0.0
    return {
        "units": round(units, 4),
        "nav": round(float(nav), 4) if nav is not None else None,
        "value": round(value, 2),
        "date": open_date,
        "source": source,
    }


def apply_opening_balances(data: dict, force: bool = False) -> bool:
    """Fill `opening` on every holding that lacks it. Returns True if any changed."""
    period_from = parse_date((data.get("statement_period") or {}).get("from"))
    changed = False
    for h in data.get("holdings", []):
        if not force and isinstance(h.get("opening"), dict):
            continue
        h["opening"] = compute_opening(h, period_from)
        changed = True
    return changed


def opening_value(holding: dict) -> float:
    return float((holding.get("opening") or {}).get("value") or 0.0)


def holding_invested(holding: dict) -> float:
    """
    Net amount put into a holding during the statement period:
    opening value + purchases − redemptions. Zero for fully exited funds.
    """
    if float(holding.get("units") or 0) <= 0.001:
        return 0.0
    txns = holding.get("transactions") or []
    inflow = sum(abs(t.get("amount") or 0) for t in txns if t.get("type") in INFLOW_TYPES)
    outflow = sum(abs(t.get("amount") or 0) for t in txns if t.get("type") in OUTFLOW_TYPES)
    return opening_value(holding) + inflow - outflow
