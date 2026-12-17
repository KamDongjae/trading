"""Read USD-M funding events and value them against modeled position notional."""
import numpy as np
import pandas as pd
import requests

from score_entry_context import FEE, SLIP, entry_returns


FUNDING_API = "https://fapi.binance.com/fapi/v1/fundingRate"
MARK_API = "https://fapi.binance.com/fapi/v1/markPriceKlines"
KST = pd.Timedelta(hours=9)
MAX_PRIOR_AGE = pd.Timedelta(hours=24)
BOUNDARY = pd.Timedelta(minutes=1)
SIDE = {"LONG": 1, "SHORT": -1}
LIMIT = 100
MAX_PAGES = 200


def epoch_ms(at):
    return (at - KST).value // 10**6


def parse_events(entries, contract, start, end):
    start_ms, end_ms = epoch_ms(start), epoch_ms(end)
    if not isinstance(entries, list):
        raise ValueError(f"Incomplete funding response for {contract}")
    events = {}
    for event in entries:
        stamp, rate = int(event["fundingTime"]), float(event["fundingRate"])
        raw_mark = event.get("markPrice")
        mark = float(raw_mark) if raw_mark not in ("", None) else np.nan
        if (event["symbol"] != contract or not start_ms <= stamp <= end_ms
                or not np.isfinite(rate) or (raw_mark not in ("", None) and (not np.isfinite(mark) or mark <= 0.))):
            raise ValueError(f"Unexpected funding event for {contract}")
        key = pd.Timestamp(stamp, unit="ms") + KST
        if key in events:
            raise ValueError(f"Duplicate funding time for {contract}")
        events[key] = rate, mark
    return pd.DataFrame.from_dict(events, orient="index", columns=["rate", "mark"]).sort_index()


def fetch_page(parameters):
    for attempt in range(2):
        response = None
        try:
            response = requests.get(FUNDING_API, params=parameters, timeout=(4, 8))
            response.raise_for_status()
            page = response.json()
            if not isinstance(page, list):
                raise ValueError(f"Incomplete funding response for {parameters['symbol']}")
            return page
        except (requests.RequestException, ValueError):
            if attempt or (response is not None and response.status_code in (418, 429)):
                raise


def fetch_events(contract, start, end):
    cursor, end_ms, entries = epoch_ms(start), epoch_ms(end), []
    for _ in range(MAX_PAGES):
        page = fetch_page({"symbol": contract, "startTime": cursor, "endTime": end_ms, "limit": LIMIT})
        entries.extend(page)
        if len(page) < LIMIT:
            return entries, parse_events(entries, contract, start, end)
        following = max(int(event["fundingTime"]) for event in page) + 1
        if following <= cursor:
            break
        cursor = following
    raise ValueError(f"Incomplete funding response for {contract}")


def mark_candle(contract, stamp):
    minute = stamp.floor("min")
    if stamp - minute > pd.Timedelta(seconds=1):
        raise ValueError("A missing settlement mark falls outside the first second of its minute")
    start = epoch_ms(minute)
    response = requests.get(MARK_API, params={"symbol": contract, "interval": "1m", "startTime": start,
                                             "endTime": start + 59_999, "limit": 1}, timeout=(4, 8))
    response.raise_for_status()
    bars = response.json()
    if not isinstance(bars, list) or len(bars) != 1 or bars[0][0] != start or bars[0][6] != start + 59_999:
        raise ValueError("The mark candle does not match the settlement minute")
    return bars[0]


def mark_open(contract, stamp):
    value = float(mark_candle(contract, stamp)[1])
    if not np.isfinite(value) or value <= 0.:
        raise ValueError("The settlement-minute mark candle has an invalid open")
    return value


def mark_range(contract, stamp):
    open_price, high, low, close = map(float, mark_candle(contract, stamp)[1:5])
    if not np.isfinite([open_price, high, low, close]).all() or not 0. < low <= min(open_price, close) <= max(open_price, close) <= high:
        raise ValueError("The settlement-minute mark candle has invalid bounds")
    return low, high


def position_payments(row, entry, events):
    held = events.loc[(events.index > row.timestamp) & (events.index < row.complete_at)]
    side = SIDE[row.verdict]
    return -100. * side * (held.rate * held.mark) / (entry * (1. + side * SLIP))


def opposite_returns(rows):
    """Recover opposite-side price and funding returns from the same verified fill."""
    direction = rows.verdict.map(SIDE)
    ratio = (1. + direction * (rows.price_net_pct / 100. + FEE)) / (1. - direction * FEE)
    ratio *= (1. + direction * SLIP) / (1. - direction * SLIP)
    if not np.isfinite(ratio).all() or not ratio.gt(0.).all():
        raise ValueError("The original price return implies an invalid underlying price ratio")
    other = rows.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})
    _, other_price = entry_returns(other, 1., ratio)
    other_funding = -rows.funding_pct * (1. + direction * SLIP) / (1. - direction * SLIP)
    return other, other_price, other_funding


def exit_funding_bounds(amounts, exit_close_at):
    exit_open_at = exit_close_at - BOUNDARY
    paid = amounts.loc[amounts.index < exit_open_at].sum()
    uncertain = amounts.loc[(amounts.index >= exit_open_at) & (amounts.index < exit_close_at)]
    return float(paid + uncertain.clip(upper=0.).sum()), float(paid + uncertain.clip(lower=0.).sum()), not uncertain.empty


def cashflows(row, entry, events, *, require_after=False, fill_missing_mark=None):
    # Public settlement times can differ slightly from individual account postings.
    if (events.empty or events.index.min() >= row.timestamp or (require_after and events.index.max() <= row.complete_at)):
        raise ValueError("The public payment history could not establish coverage for the position")
    near_open = (abs(events.index - row.timestamp) <= BOUNDARY).any()
    near_exit = (abs(events.index - row.complete_at) <= BOUNDARY).any()
    if near_open or near_exit:
        raise ValueError("A public funding time is within one minute of a modeled fill")
    cash = events.loc[(events.index > row.timestamp) & (events.index < row.complete_at)].copy()
    missing = cash.index[cash.mark.isna()]
    if len(missing) and fill_missing_mark is None:
        raise ValueError("A held funding payment has no exact public settlement mark")
    for stamp in missing:
        cash.at[stamp, "mark"] = fill_missing_mark(row.contract, stamp)
    previous = events.loc[(events.index < row.signal_at) & (events.index >= row.signal_at - MAX_PRIOR_AGE), "rate"]
    side = SIDE[row.verdict]
    adjusted_entry = entry * (1 + side * SLIP)
    if not (np.isfinite(adjusted_entry) and adjusted_entry > 0.):
        raise ValueError("Invalid modeled entry price")
    result = -100 * side * float((cash.rate * cash.mark).sum()) / adjusted_entry
    return {"funding_pct": result, "all_in_net_pct": row.net_pct + result, "payments_while_open": len(cash),
            "mark_open_estimates": len(missing),
            "prior_paying_rate_bps": float(10_000 * side * previous.iat[-1]) if len(previous) else None,
            "last_prior_payment_kst": previous.index[-1].isoformat() if len(previous) else None}
