"""Validate separately sealed BTC direction probabilities against one funded paper clock."""
import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_btc_payoff as model
from score_entry_binance_candle_funding_paired_direction import opposite_returns
from score_entry_net_policy_audit import TARGET, score_win_order


HEADS = ["btc_long_probability", "btc_short_probability"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS btc_payoff_paper_direction_score (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    btc_long_probability REAL NOT NULL CHECK (btc_long_probability BETWEEN 0 AND 1),
    btc_short_probability REAL NOT NULL CHECK (btc_short_probability BETWEEN 0 AND 1),
    PRIMARY KEY (revision, signal_at),
    CHECK (btc_long_probability + btc_short_probability <= 1.000000000001),
    FOREIGN KEY (revision, signal_at) REFERENCES btc_payoff_paper_forecast(revision, signal_at)
);
"""


def funded_sides(rows):
    known = rows.loc[rows.net_pct.notna()].copy()
    if known.empty:
        return known.assign(long_net=pd.Series(dtype=float), short_net=pd.Series(dtype=float))
    side = known.verdict.eq("LONG")
    if not np.isfinite(known[["price_net_pct", "funding_pct", "net_pct"]].to_numpy(dtype=float)).all() or not np.allclose(
            known.price_net_pct + known.funding_pct, known.net_pct, rtol=0., atol=1e-10):
        raise ValueError("The sealed position needs separately verified price and funding components")
    _, price, funding = opposite_returns(known)
    reverse = price + funding
    return known.assign(long_net=known.net_pct.where(side, reverse), short_net=reverse.where(side, known.net_pct))


def evaluate(paired):
    published = paired.dropna(subset=HEADS)
    if not published.empty:
        p = published[HEADS]
        selected = p.btc_long_probability.where(published.verdict.eq("LONG"), p.btc_short_probability)
        if (not np.isfinite(p.to_numpy()).all() or (p < 0.).any(axis=None) or p.sum(axis=1).gt(1. + 1e-12).any()
                or not np.allclose(selected, published.btc_probability, atol=1e-12, rtol=0.)):
            raise ValueError("The two BTC probabilities must reproduce the sealed score of the original direction")
    bank = model.AUDIT.BOOK(published)
    outcomes = funded_sides(bank)
    if (outcomes.long_net.gt(0.) & outcomes.short_net.gt(0.)).any():
        raise ValueError("Both sides cannot have a positive net return on the same fully priced contract")

    def compare(rows):
        original = rows.assign(p_calibrated_long=rows.p_long, p_calibrated_short=rows.p_short)
        btc_long = rows.btc_long_probability.gt(rows.btc_short_probability)
        use_long = btc_long | (rows.btc_long_probability.eq(rows.btc_short_probability) & rows.verdict.eq("LONG"))
        btc = rows.assign(p_calibrated_long=rows.btc_long_probability, p_calibrated_short=rows.btc_short_probability,
                          verdict=np.where(use_long, "LONG", "SHORT"), net_pct=rows.long_net.where(use_long, rows.short_net),
                          probability=rows.btc_long_probability.where(use_long, rows.btc_short_probability))
        change = btc.verdict.ne(rows.verdict)
        qualified = btc.loc[btc.probability.ge(TARGET)]
        group = ("block_start", "market_regime", "verdict")
        return {"exact_funded_clocks": len(rows), "btc_direction_changes": int(change.sum()),
                "direction_changes_at_55": int(change.loc[qualified.index].sum()),
                "original_net": model.AUDIT.quality(rows), "btc_direction_net": model.AUDIT.quality(btc),
                "btc_direction_net_at_55": model.AUDIT.quality(qualified),
                "delta_on_switched_clocks_pct": float((btc.net_pct - rows.net_pct).loc[change].sum()),
                "original_forecast": model.JOINT.diagnostics(original), "btc_forecast": model.JOINT.diagnostics(btc),
                "original_score_order": score_win_order(original, "probability", group),
                "btc_score_order": score_win_order(btc, "probability", group)}

    return {"published_both_heads": len(published), "legacy_single_head_clocks": len(paired) - len(published),
            "disjoint_clocks": len(bank), "results": compare(outcomes),
            "by_regime": {state: compare(outcomes.loc[outcomes.market_regime.eq(state)]) for state in model.JOINT.CALIBRATION.STATES}}
