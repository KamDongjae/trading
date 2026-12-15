"""Compare the first and second raw Binance directional candidates at identical paper clocks."""

import json

import joblib
import pandas as pd

import score_entry_binance_candle_forward as storage
from score_entry_net_policy_audit import MIN_CALIBRATION, ROOT, TARGET, kst_now, observed_target


PLAN = ROOT / "results/.cache/binance_leader_rank_paper.joblib"
RANK = 2


def load(parent, path=PLAN):
    import score_entry_binance_candle_universe_calibration_paper as universe

    if not path.is_file():
        return None
    saved = joblib.load(path)
    if (saved["revision"] != universe.identity(saved) or saved["universe_revision"] != parent["revision"]
            or saved["expanded_revision"] != parent["expanded_revision"] or saved["rank"] != RANK
            or any(saved[key] != parent[key] for key in universe.COSTS)
            or pd.Timestamp(saved["registered_at_kst"]) <= pd.Timestamp(parent["registered_at_kst"])):
        raise ValueError("Use the original directional book, score rank and modeled costs")
    return saved


def register(parent, *, path=PLAN, now=kst_now):
    import score_entry_binance_candle_universe_calibration_paper as universe

    if path.is_file():
        return load(parent, path)
    meta = {**{key: parent[key] for key in universe.COSTS}, "rank": RANK, "universe_revision": parent["revision"],
            "expanded_revision": parent["expanded_revision"], "registered_at_kst": now().isoformat()}
    meta["revision"] = universe.identity(meta)
    storage.save_once(path, meta)
    return load(parent, path)


def revision(meta, side):
    return f"{meta['revision']}-rank-{RANK}-{side.lower()}"


def publish(db, plan, book, leaders, clock, signal, parent_seal, now):
    import score_entry_binance_candle_universe_calibration_paper as universe

    if not pd.Timestamp(plan["registered_at_kst"]) < signal:
        return {"status": "outside_publication_window"}
    if len(book) < RANK:
        return {"status": "insufficient_closed_candidates"}
    picks = {}
    for side, head in universe.SIDE_HEADS.items():
        ranked = book.sort_values([head, "contract"], ascending=[False, True])
        row = ranked.iloc[RANK - 1]
        if ranked.iloc[0].contract != leaders[side].contract or row.contract == leaders[side].contract:
            raise ValueError("Rank two must follow the original highest-scoring distinct contract in the same direction")
        picks[side] = (row, float(row[head]))
    decided = max(now(), parent_seal)
    if not signal <= decided < pd.Timestamp(clock["fill_at"]):
        return {"status": "missed_paper_fill"}
    db.executemany("""INSERT INTO calibrated_paper_signal
                      (revision,signal_at,fill_at,complete_at,market_regime,contract,ticker,verdict,probability,p_long,p_short,sealed_at,admitted)
                      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0)""",
                   [(revision(plan, side), signal.isoformat(), clock["fill_at"], clock["complete_at"], row.market_regime,
                     row.contract, row.ticker, side, probability, float(row.p_calibrated_long), float(row.p_calibrated_short), decided.isoformat())
                    for side, (row, probability) in picks.items()])
    return {"status": "sealed_before_fill", "decided_at_kst": decided.isoformat(),
            "rank_two": {side: {"contract": row.contract, "probability": probability} for side, (row, probability) in picks.items()}}


def match(top, second, side):
    for arm in (top, second):
        if not arm.verdict.eq(side).all() or not arm.probability.eq(arm[f"p_{side.lower()}"]).all() or not arm.signal_at.is_unique:
            raise ValueError("Match only the original raw directional forecasts")
    fields = ["contract", "ticker", "timestamp", "complete_at", "market_regime", "probability", "net_pct"]
    if "opposite_net_pct" in top and "opposite_net_pct" in second:
        fields.append("opposite_net_pct")
    shares = second.join(top.set_index("signal_at")[fields].add_prefix("top_"), on="signal_at", validate="one_to_one")
    if (not shares.top_timestamp.eq(shares.timestamp).all()
            or not shares.top_complete_at.eq(shares.complete_at).all() or not shares.top_market_regime.eq(shares.market_regime).all()
            or shares.contract.eq(shares.top_contract).any() or not shares.top_probability.ge(shares.probability).all()):
        raise ValueError("Compare the same modeled time, market regime and ordered but distinct contracts")
    return shares


def pair(plan, top, second, side, observed):
    for arm in (top, second):
        if arm.admitted.ne(0).any() or not arm.sealed_at.lt(arm.timestamp).all() or not arm.signal_at.is_unique:
            raise ValueError("Observe each raw directional leader before the paper fill")
    available = second.loc[second.sealed_at.le(observed)]
    leader_seals = available.signal_at.map(top.set_index("signal_at").sealed_at)
    if not available.signal_at.gt(pd.Timestamp(plan["registered_at_kst"])).all() or not leader_seals.le(available.sealed_at).all():
        raise ValueError("A runner-up must be sealed after registration and after the first-place forecast")
    return match(top, available, side)


def measure(offers, observed):
    import score_entry_binance_candle_funded_cost_frontier as frontier
    import score_entry_binance_candle_funding_broader_calibration as audit

    book = audit.BOOK(offers, score="top_probability")
    due = book.loc[book.complete_at.le(observed)]
    paid = due.dropna(subset=["net_pct", "top_net_pct"])
    delta = paid.net_pct - paid.top_net_pct
    better_head = paid.top_probability.gt(paid.probability)
    top_win, second_win = paid.top_net_pct.gt(0.), paid.net_pct.gt(0.)
    disagreements = paid.loc[better_head & top_win.ne(second_win)]
    winner = disagreements.top_net_pct.gt(0.)
    omissions = {month.isoformat(): float(delta.loc[paid.block_start.ne(month)].sum()) for month in paid.block_start.unique()}
    order = {month.isoformat(): float(100. * remaining.mean()) for month in disagreements.block_start.unique()
             if len(remaining := winner.loc[disagreements.block_start.ne(month)])}
    return {"paired_signals": len(offers), "nonoverlap_paper_clocks": len(book), "awaiting_close": len(book) - len(due),
            "due_without_both_funded": len(due) - len(paid), "all_in_rank_1": audit.quality(paid.assign(net_pct=paid.top_net_pct))["verified"],
            "all_in_rank_2": audit.quality(paid)["verified"], "rank_2_delta_pct": float(delta.sum()), "rank_2_omit_month_delta_pct": omissions,
            "only_rank_1_won": int((top_win & ~second_win).sum()), "only_rank_2_won": int((second_win & ~top_win).sum()),
            "both_lost": int((~top_win & ~second_win).sum()), "distinct_score_win_loss_clocks": len(disagreements),
            "higher_score_won_pct": float(100. * winner.mean()) if len(winner) else None, "higher_score_won_omit_month_pct": order,
            "higher_score_order_supported": bool(len(winner) >= MIN_CALIBRATION and len(order) >= 3 and min(order.values()) > 50.),
            "rank_2_passes_55_and_profit": bool(len(due) == len(paid) and frontier.robust_at_cost(paid)),
            "rank_2_improves_after_each_omission": bool(len(omissions) >= 3 and min(omissions.values()) > 0.)}


def depth_observation(pairs, observed):
    from score_entry_binance_candle_funding_broader_calibration import execute
    from score_entry_binance_candle_universe_calibration_paper import adaptive

    fields = ["top_net_pct", "top_opposite_net_pct", "net_pct", "opposite_net_pct"]
    if any(not set(fields).issubset(book.columns) for book in pairs.values()):
        return {"status": "awaiting_opposite_funding"}
    left, right = (pairs[side].set_index("signal_at") for side in ("LONG", "SHORT"))
    clocks = left.index.intersection(right.index)
    left, right = left.loc[clocks], right.loc[clocks]
    identity = ["timestamp", "complete_at", "market_regime"]
    if not left[identity].equals(right[identity]):
        raise ValueError("Both rank pairs must retain the same sealed execution window")
    sides = left[fields].add_prefix("long_").join(right[fields].add_prefix("short_"), validate="one_to_one")
    long = left.top_probability.ge(right.top_probability)
    baseline = left[identity + ["block_start"]].assign(
        ticker=left.top_ticker.where(long, right.top_ticker), contract=left.top_contract.where(long, right.top_contract),
        verdict=left.verdict.where(long, right.verdict), probability=left.top_probability.where(long, right.top_probability),
        net_pct=left.top_net_pct.where(long, right.top_net_pct))
    baseline = baseline.join(sides, validate="one_to_one").reset_index()
    primary_fields = [key for key in sides if "_top_" in key]

    booked = execute(baseline.loc[baseline.probability.ge(TARGET)], "probability")

    def measure(offers, positions):
        due = offers.complete_at.le(observed)
        complete = offers[list(sides)].notna().all(axis=1)
        exact = positions.loc[positions.signal_at.isin(offers.loc[due & complete, "signal_at"])]
        primary = exact[primary_fields].max(axis=1)
        expanded = exact[list(sides)].max(axis=1)
        return {"sealed_clocks": len(offers), "funded_clocks": int((due & complete).sum()),
                "due_without_complete_menu": int((due & ~complete).sum()), "raw_55_positions": len(positions),
                "raw_55_funded": observed_target(exact.net_pct), "rank_one_wins_in_hindsight": int(primary.gt(0.).sum()),
                "rank_one_and_two_wins_in_hindsight": int(expanded.gt(0.).sum()),
                "only_runner_contract_could_win": int((primary.le(0.) & expanded.gt(0.)).sum())}

    return {"status": "observing", "observed_at_kst": observed.isoformat(), "overall": measure(baseline, booked), "by_regime": {
        state: measure(baseline.loc[baseline.market_regime.eq(state)], booked.loc[booked.market_regime.eq(state)])
        for state in adaptive.STATES}}


def summarize(plan, top, rank_two, observed):
    import score_entry_binance_candle_universe_calibration_paper as universe

    scopes, pairs = {}, {}
    for side in universe.SIDE_HEADS:
        offered = pair(plan, top[side], rank_two[side], side, observed)
        pairs[side] = offered
        views = {"all": offered, **{state: offered.loc[offered.market_regime.eq(state)] for state in universe.adaptive.STATES}}
        scopes[side] = {name: {"all_scores": measure(rows, observed),
                              "both_at_55": measure(rows.loc[rows.probability.ge(TARGET)], observed)} for name, rows in views.items()}
    try:
        depth = depth_observation(pairs, observed)
    except (KeyError, TypeError, ValueError) as error:
        depth = {"status": "unavailable", "detail": str(error)}
    return {**plan, "status": "observing", "mode": "same_direction_paper_comparison", "by_side": scopes,
            "rank_depth_observation": depth}


if __name__ == "__main__":
    import argparse
    import score_entry_binance_candle_universe_calibration_paper as universe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    parent = joblib.load(universe.PLAN)["metadata"]
    print(json.dumps(register(parent), ensure_ascii=False), flush=True)
