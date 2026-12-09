"""Classify logged entry events and market conditions at the observation time."""
import pandas as pd

FEE, SLIP = .0004, .007


def entry_returns(direction, fill_price, exit_price):
    side = direction.map({"LONG": 1, "SHORT": -1})
    entry = fill_price * (1 + side * SLIP)
    exit_fill = exit_price * (1 - side * SLIP)
    ratio = exit_fill / entry
    return 100 * side * (exit_price / fill_price - 1), 100 * (side * (ratio - 1) - FEE * (1 + ratio))


def new_entry_signals(market):
    previous = market.verdict.fillna("").groupby(market.ticker).shift()
    directional = market.verdict.isin(("LONG", "SHORT"))
    seen = market.loc[directional].groupby(["ticker", "verdict"]).timestamp.diff().reindex(market.index)
    return directional & market.verdict.ne(previous) & (seen.isna() | seen.ge(pd.Timedelta(hours=6)))


def five_regimes(data):
    momentum = data.groupby("timestamp").chg_30m_pct.transform("median")
    names = data.regime.replace({"상승장": "up", "하락장": "down", "횡보장": "range"})
    volatile = names.eq("고변동성")
    names = names.mask(volatile & momentum.gt(0), "surge")
    names = names.mask(volatile & momentum.lt(0), "crash")
    return names.where(names.isin(("up", "down", "range", "surge", "crash")), "unknown")


def snapshot_regimes(data):
    """Replay the EMA/ATR market classification from complete current snapshots."""
    required = {"price", "ema20", "ema60", "ema120", "atr_pct"}
    if not required <= set(data):
        return pd.Series("unknown", index=data.index)
    price, e20, e60, e120, atr = (
        pd.to_numeric(data[name], errors="coerce")
        for name in ("price", "ema20", "ema60", "ema120", "atr_pct")
    )
    features = pd.DataFrame({
        "bull": price.gt(e20) & e20.gt(e60) & e60.gt(e120),
        "bear": price.lt(e20) & e20.lt(e60) & e60.lt(e120),
        "atr": atr.where(atr.gt(0)),
        "ready": price.gt(0) & e20.gt(0) & e60.gt(0) & e120.gt(0) & atr.gt(0),
        "momentum": pd.to_numeric(data.chg_30m_pct, errors="coerce"),
        "timestamp": data.timestamp,
    })
    by_time = features.groupby("timestamp").agg(
        count=("ready", "size"), ready=("ready", "sum"), bull=("bull", "sum"), bear=("bear", "sum"),
        atr=("atr", "mean"), momentum=("momentum", "median"),
    )
    reference = by_time["count"].rolling("6h", closed="left").max()
    expected = reference.combine(by_time["count"], max, fill_value=0)
    complete = reference.notna() & by_time.ready.ge(.8 * expected)
    bias = (by_time.bull - by_time.bear) / (by_time.bull + by_time.bear).replace(0, float("nan"))
    fast = by_time.atr.ge(2.0)
    names = pd.Series("range", index=by_time.index).mask(bias.ge(.15), "up").mask(bias.le(-.15), "down")
    names = names.mask(fast, "unknown").mask(fast & by_time.momentum.gt(0), "surge")
    names = names.mask(fast & by_time.momentum.lt(0), "crash").where(complete, "unknown")
    return data.timestamp.map(names)
