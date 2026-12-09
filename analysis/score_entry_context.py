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
