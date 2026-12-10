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


def prefill_opportunities(market, observed, publication, started, window, *, model_start=None, model_active=True):
    """Partition visible signal edges by whether we can still publish before their next quote."""
    signals = new_entry_signals(market) & market.timestamp.between(started, observed)
    latest = market.loc[market.timestamp.le(observed)].groupby("ticker").timestamp.max()
    states = pd.Series("eligible_at_poll", index=market.index)
    states = states.mask(market.timestamp.lt(publication - window), "outside_publication_window")
    states = states.mask(market.timestamp.lt(market.ticker.map(latest)), "later_quote_already_visible")
    if model_start is not None:
        states = states.mask(market.timestamp.lt(model_start), "before_model_freeze")
    if not model_active:
        states.loc[:] = "model_expired"
    counts = states.loc[signals].value_counts()
    reasons = ("eligible_at_poll", "later_quote_already_visible", "outside_publication_window",
               "before_model_freeze", "model_expired")
    return signals & states.eq("eligible_at_poll"), {
        "observed_signal_edges_in_loaded_tape_since_start": int(signals.sum()),
        **{name: int(counts.get(name, 0)) for name in reasons},
    }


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
