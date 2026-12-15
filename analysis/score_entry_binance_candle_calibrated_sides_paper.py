"""Track the best liquid long and short forecast on the same paper clock."""
import math

import pandas as pd

import score_entry_binance_candle_funded_calibrated_transfer as study
import score_entry_binance_candle_funding_paper_costs as funding
from score_entry_net_policy_audit import score_win_order


SIDES = ("LONG", "SHORT")
CLOCK = ["signal_at", "timestamp", "complete_at", "market_regime"]


def revision(base, side):
    return f"{base}:highest_liquid_{side.lower()}"


def best_offers(scores):
    offers = {}
    for side in SIDES:
        row = study.score_for_side(scores, side).sort_values(["probability", "contract"], ascending=[False, True]).iloc[0]
        offers[side] = {"contract": row.contract, "ticker": row.ticker, "probability": float(row.probability),
                        "p_long": float(row.p_calibrated_long), "p_short": float(row.p_calibrated_short)}
    return offers


def publish(db, timing, offers, signal, now, exchange_clock):
    base, clock = timing["revision"], signal.isoformat()
    original = db.execute("SELECT * FROM calibrated_paper_signal WHERE revision=? AND signal_at=? AND sealed_at IS NOT NULL",
                          (base, clock)).fetchone()
    if original is None:
        return "no_parent_forecast"
    keys = tuple(revision(base, side) for side in SIDES)
    existing = db.execute("SELECT COUNT(*) FROM calibrated_paper_signal WHERE signal_at=? AND revision IN (?, ?) AND sealed_at IS NOT NULL",
                          (clock, *keys)).fetchone()[0]
    if existing:
        if existing != len(SIDES):
            raise ValueError("A paired signal cannot have just one sealed side")
        return "sealed_before_fill"
    fill = pd.Timestamp(original["fill_at"])
    if not signal <= now() < fill:
        return "outside_publication_window"
    control = offers[original["verdict"]]
    if (control["contract"] != original["contract"] or not math.isclose(
            control["probability"], original["probability"], rel_tol=0., abs_tol=1e-12)
            or max(offer["probability"] for offer in offers.values()) > original["probability"] + 1e-12):
        return "different_parent_forecast"
    values = []
    for side, trial in zip(SIDES, keys, strict=True):
        offer = offers[side]
        p, long, short = (offer[field] for field in ("probability", "p_long", "p_short"))
        if (not all(math.isfinite(value) and 0. <= value <= 1. for value in (p, long, short))
                or long + short > 1. + 1e-12 or not math.isclose(p, offer[f"p_{side.lower()}"], rel_tol=0., abs_tol=1e-12)):
            raise ValueError("The two calibrated scores must match the sealed candidate side")
        values.append((trial, clock, original["fill_at"], original["complete_at"], original["market_regime"],
                       offer["contract"], offer["ticker"], side, p, long, short))
    checked = max(exchange_clock(), pd.Timestamp(original["sealed_at"]))
    with db:
        db.execute("BEGIN IMMEDIATE")
        sealed = max(checked, now())
        if sealed >= fill:
            return "missed_paper_fill"
        db.executemany("""INSERT OR IGNORE INTO calibrated_paper_signal
                       (revision,signal_at,fill_at,complete_at,market_regime,contract,ticker,verdict,probability,p_long,p_short,sealed_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", [(*row, sealed.isoformat()) for row in values])
        count = db.execute("SELECT COUNT(*) FROM calibrated_paper_signal WHERE signal_at=? AND revision IN (?, ?) AND sealed_at IS NOT NULL",
                           (clock, *keys)).fetchone()[0]
        if count != len(values):
            raise ValueError("Both directions must be sealed in the same transaction")
    return "sealed_before_fill"


def evaluate(books, timing, observed):
    long, short = (books[side] for side in SIDES)
    if any(not book.verdict.eq(side).all() for side, book in books.items()):
        raise ValueError("Each directional ledger must retain its registered side")
    pairs = long[CLOCK + ["ticker", "probability", "contract", "net_pct", "sealed_at"]].merge(
        short[CLOCK + ["probability", "contract", "net_pct", "sealed_at"]], on=CLOCK, suffixes=("_long", "_short"),
        validate="one_to_one")
    if len(pairs) != len(long) or len(pairs) != len(short) or not pairs.sealed_at_long.eq(pairs.sealed_at_short).all():
        raise ValueError("The directional forecasts must have the same signal, fill, exit and seal")
    pairs = study.AUDIT.BOOK(pairs.rename(columns={"probability_long": "probability"}))
    settled = pairs.net_pct_long.notna() & pairs.net_pct_short.notna()
    paid_pairs = pairs.loc[settled]
    floor = timing["score_floor"]
    arms = {}
    for side, book in books.items():
        kept = study.AUDIT.BOOK(book.loc[book.probability.ge(floor)])
        paid_side = study.AUDIT.BOOK(book).dropna(subset=["net_pct"])
        qualified = funding.paper_position_sample(kept, observed, True)
        qualified["passes_55_and_positive_net_with_funding"] &= study.frontier.robust_at_cost(
            kept.dropna(subset=["net_pct"]))
        arms[side] = {"all": funding.paper_position_sample(book.loc[book.signal_at.isin(pairs.signal_at)], observed, True),
                      "matched": funding.paper_position_sample(book.loc[book.signal_at.isin(paid_pairs.signal_at)], observed, True),
                      "above_floor": qualified,
                      "score_order": score_win_order(paid_side, "probability", ("block_start", "market_regime"))}
    above = paid_pairs.loc[paid_pairs.probability.ge(floor) & paid_pairs.probability_short.ge(floor)]
    return {"sealed_same_clock": len(long), "disjoint_same_clock": len(pairs), "funded_same_clock": len(paid_pairs),
            "different_contract_same_clock": int(pairs.contract_long.ne(pairs.contract_short).sum()),
            "both_above_floor_funded_clocks": len(above),
            "long_minus_short_funded_net_pct": float((paid_pairs.net_pct_long - paid_pairs.net_pct_short).sum()),
            "long_minus_short_both_above_floor_net_pct": float((above.net_pct_long - above.net_pct_short).sum()),
            "arms": arms}


def summarize(books, timing, observed, scan):
    return {"status": "observing", "scan": scan, "all": evaluate(books, timing, observed),
            "by_regime": {state: evaluate({side: book.loc[book.market_regime.eq(state)] for side, book in books.items()},
                                          timing, observed) for state in study.CALIBRATION.STATES}}
