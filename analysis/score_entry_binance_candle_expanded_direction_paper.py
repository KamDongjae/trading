"""Pair the registered direction and the expanded direction before the same paper fill."""

from types import SimpleNamespace

import pandas as pd

import score_entry_binance_candle_funded_calibrated_exits as exits
import score_entry_binance_candle_funded_score_order_gate as ordering
from score_entry_binance_funding_payments import cashflows
from score_entry_context import entry_returns


SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_expanded_direction_pair (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    parent_revision TEXT NOT NULL,
    paired_at TEXT NOT NULL,
    original_net_pct REAL,
    PRIMARY KEY (revision, signal_at),
    CHECK (revision <> parent_revision AND paired_at >= signal_at)
);
"""

MATCH = """original.signal_at = candidate.signal_at AND original.fill_at = candidate.fill_at
           AND original.complete_at = candidate.complete_at AND original.contract = candidate.contract
           AND original.market_regime = candidate.market_regime"""


def seal(db, timing, signal, now, exchange_clock):
    key = timing["revision"], signal.isoformat()
    if db.execute("SELECT 1 FROM paper_expanded_direction_pair WHERE revision=? AND signal_at=?", key).fetchone():
        return "paired_before_fill"
    paired_at = max(now(), exchange_clock()).isoformat()
    with db:
        inserted = db.execute(f"""INSERT OR IGNORE INTO paper_expanded_direction_pair
                                  (revision, signal_at, parent_revision, paired_at)
                                  SELECT candidate.revision, candidate.signal_at, original.revision, :paired_at
                                  FROM calibrated_paper_signal candidate JOIN calibrated_paper_signal original ON {MATCH}
                                  WHERE candidate.revision=:revision AND candidate.signal_at=:signal_at
                                  AND original.revision=:parent_revision AND candidate.signal_at>:registered_at
                                  AND original.sealed_at<=:paired_at AND candidate.sealed_at<=:paired_at
                                  AND :paired_at<candidate.fill_at""",
                              {"revision": key[0], "signal_at": key[1], "paired_at": paired_at,
                               "parent_revision": timing["parent_revision"], "registered_at": timing["registered_at_kst"]})
        if inserted.rowcount or db.execute("SELECT 1 FROM paper_expanded_direction_pair WHERE revision=? AND signal_at=?", key).fetchone():
            return "paired_before_fill"
    return "missing_match_before_fill"


def paired_signals(db, timing):
    pairs = pd.read_sql_query(f"""SELECT pair.signal_at, pair.original_net_pct, original.verdict AS original_direction,
                                         original.probability AS original_probability, original.admitted AS original_admitted
                                  FROM paper_expanded_direction_pair pair
                                  LEFT JOIN calibrated_paper_signal candidate
                                    ON candidate.revision=pair.revision AND candidate.signal_at=pair.signal_at
                                    AND candidate.sealed_at<=pair.paired_at AND pair.paired_at<candidate.fill_at
                                  LEFT JOIN calibrated_paper_signal original
                                    ON original.revision=? AND pair.parent_revision=original.revision AND {MATCH}
                                    AND original.sealed_at<=pair.paired_at
                                  WHERE pair.revision=?""", db, params=(timing["parent_revision"], timing["revision"]))
    pairs["signal_at"] = pd.to_datetime(pairs.signal_at, format="ISO8601")
    if pairs.original_direction.isna().any() or pairs.signal_at.le(pd.Timestamp(timing["registered_at_kst"])).any():
        raise ValueError("A direction pair lost its matching pre-fill forecasts")
    return pairs.set_index("signal_at")


def original_return(row, verdict, exit_price, events):
    _, net = entry_returns(pd.Series([verdict]), row.entry_price, exit_price)
    original = SimpleNamespace(contract=row.contract, verdict=verdict, signal_at=row.signal_at, timestamp=row.timestamp,
                               complete_at=row.complete_at, net_pct=float(net.iat[0]))
    return cashflows(original, row.entry_price, events)["all_in_net_pct"]


def report(fixed, pairs, observed):
    if not pairs.index.isin(fixed.signal_at).all():
        raise ValueError("Each paired result requires its registered expanded forecast")
    rows = fixed.loc[fixed.signal_at.isin(pairs.index)].join(pairs, on="signal_at", validate="one_to_one")
    if not rows.net_pct.notna().equals(rows.original_net_pct.notna()):
        raise ValueError("Both paired directions must settle atomically")
    baseline = rows.assign(net_pct=rows.original_net_pct, optimistic_net_pct=rows.original_net_pct,
                           verdict=rows.original_direction, probability=rows.original_probability)
    changed = rows.verdict.ne(rows.original_direction)

    def evidence(admitted):
        mature = admitted.loc[admitted.complete_at.le(observed)]
        results = exits.paired_result(mature, rows, baseline)
        ranked = mature.dropna(subset=["net_pct"])
        order = ordering.concordance(ranked, ("market_regime", "verdict"))
        return {"admitted": len(admitted), "also_admitted_by_original": int(admitted.original_admitted.eq(1).sum()),
                "awaiting_four_hours": len(admitted) - len(mature), "expanded_direction": results["pessimistic_funding"],
                "original_direction": results["fixed_4h"], "unverified": results["unverified"],
                "net_delta_pct": results["increment_vs_fixed_net_pct"], "omit_each_month": results["omit_each_month"],
                "score_order": order, "passes_forward_validation": bool(results["qualified"] and order["ordering_supported"])}

    admitted = rows.loc[rows.admitted.eq(1)]
    flipped = admitted.loc[changed.loc[admitted.index]]
    return {"sealed_pairs": len(rows), "changed_forecasts": int(changed.sum()),
            "verified_pairs": int(rows.net_pct.notna().sum()), "all_admissions": evidence(admitted),
            "changed_direction_admissions": evidence(flipped),
            "changed_direction_by_regime": {state: evidence(flipped.loc[flipped.market_regime.eq(state)])
                                             for state in ordering.holdout.STATES}}
