"""Reprice a fixed sample of second-ranked Binance directional leaders."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as expanded
import score_entry_binance_candle_funded_directional_rescore as rescore
import score_entry_binance_candle_leader_rank_paper as rank
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PRIOR, SCORE, STUDY = rescore.prior, rescore.SCORE, rescore.STUDY
OUT = PRIOR.OUT.with_stem("score_entry_binance_candle_funded_rank_two_replay")
RECEIPTS = OUT.parent / ".cache/binance_funded_rank_two_replay_receipts.json"
PER_REGIME = 48
CLOCK = [*PRIOR.TOP.CLOCK, "calendar", "scope", "cohort"]
FIELDS = [*CLOCK, "contract", "ticker", "verdict", "probability", *universe.SIDE_HEADS.values()]


def sample(held):
    calendar = held[CLOCK].drop_duplicates().sort_values("timestamp")
    if not calendar.signal_at.is_unique or calendar.timestamp.shift(-1).lt(calendar.complete_at).any():
        raise ValueError("Keep each pre-existing evaluation clock disjoint")
    calendar["priority"] = [sha256(f"binance-rank-two-v1/{name}/{state}/{asof.isoformat()}".encode()).hexdigest()
                            for name, state, asof in calendar[["calendar", "market_regime", "signal_at"]].itertuples(index=False, name=None)]
    selected = calendar.sort_values("priority").groupby(["calendar", "market_regime"], sort=False).head(PER_REGIME)
    return selected[CLOCK].sort_values("signal_at").reset_index(drop=True)


def prepare(archived, held, sources, model, *, since=SCORE.REPLAY.BEFORE_2026, output=OUT):
    clocks = sample(held)
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[PRIOR.TOP.CLOCK],
                                         since=since, include_turnover=True)
    with threadpool_limits(limits=1):
        probs = model.predict_proba(features[SCORE.expansion.FEATURES])
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1., rtol=0., atol=1e-10):
        raise ValueError("The original official model must score the sampled books with normalized probabilities")
    book = features[[*PRIOR.TOP.CLOCK, "contract", "ticker"]].assign(p_calibrated_long=probs[:, 1], p_calibrated_short=probs[:, 2])
    book = book.merge(clocks[["signal_at", "calendar", "scope", "cohort"]], on="signal_at", validate="many_to_one")
    if book.duplicated(["signal_at", "contract"]).any():
        raise ValueError("Keep distinct contracts before choosing two leaders")
    replacements = {}
    for side, head in universe.SIDE_HEADS.items():
        order = book.sort_values(["signal_at", head, "contract"], ascending=[True, False, True])
        positions = order.groupby("signal_at", sort=False).cumcount() + 1
        actual = order.loc[positions.eq(1)].set_index("signal_at").sort_index()
        reference = held.loc[held.verdict.eq(side) & held.signal_at.isin(clocks.signal_at)].set_index("signal_at").sort_index()
        identity = ["contract", "ticker", *[key for key in CLOCK if key != "signal_at"]]
        if (not actual[identity].equals(reference[identity]) or not np.allclose(
                actual[list(universe.SIDE_HEADS.values())], reference[list(universe.SIDE_HEADS.values())], rtol=0., atol=1e-10)):
            raise ValueError("Reproduce every original top directional score before using its runner-up")
        second = order.loc[positions.eq(rank.RANK)].assign(verdict=side, probability=lambda rows: rows[head])
        if not second.signal_at.reset_index(drop=True).equals(clocks.signal_at):
            raise ValueError("Each sample needs a second distinct contract in both directions")
        replacements[side] = STUDY.settlement.records(second, FIELDS)
    manifest = {"clocks": STUDY.settlement.records(clocks, CLOCK), "rank_2": replacements}
    saved = {**{key: archived[key] for key in ("revision", "expanded_revision", *universe.COSTS)},
             "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": sources,
             "sample": {"maximum_clocks_per_calendar_and_regime": PER_REGIME,
                        "clocks": len(clocks), "full_book_contract_clocks": len(book)},
             "plan": manifest, "plan_sha256": STUDY.proof_hash(manifest),
             "protocol": (f"Choose a hash-ordered sample within each recorded {since.year} calendar and closed market regime. "
                          f"Reproduce the original pre-{since.year} top long and short scores before sealing their direct runner-ups. "
                          "Only then load additional traded minute quotes and funding. Compare the identical one-position "
                          "four-hour clocks in each direction, including clocks where both reached the original 55-point floor. "
                          "The calendars have already been used in prior studies and are not fresh forward validation.")}
    write_json(output, saved)
    print("Sealed runner-ups", saved["sample"], flush=True)
    return saved


def reconcile(report, source, held, *, receipts=RECEIPTS):
    manifest = report["plan"]
    if STUDY.proof_hash(manifest) != report["plan_sha256"]:
        raise ValueError("Price only the verified fixed runner-up manifest")
    clocks = PRIOR.PARSE(pd.DataFrame(manifest["clocks"]))
    old = PRIOR.CAL.universe.pair.receipts_for_plans({"directional": source}, manifest["rank_2"])
    orders = {side: [{**row, "original_side": side} for row in rows] for side, rows in manifest["rank_2"].items()}
    observed = pd.Timestamp(report["observed_at_kst"])
    cash, coverage = PRIOR.TOP.pairs.prices(orders, old, receipts, observed)
    paid, results = {}, {}
    for side, records in manifest["rank_2"].items():
        runner = PRIOR.PARSE(pd.DataFrame(records)).join(cash, on=PRIOR.KEYS, validate="one_to_one")
        if not runner[CLOCK].equals(clocks[CLOCK]):
            raise ValueError("Keep exactly the same runner-up clocks and regime labels throughout funding")
        runner = runner.assign(net_pct=runner[f"{side.lower()}_net_pct"])
        top = held.loc[held.verdict.eq(side) & held.signal_at.isin(clocks.signal_at)].copy()
        for arm in (top, runner):
            arm["p_long"], arm["p_short"] = arm.p_calibrated_long, arm.p_calibrated_short
        pairs = rank.match(top, runner, side)
        for calendar, rows in pairs.groupby("calendar"):
            by_state = {"all": rows, **{state: rows.loc[rows.market_regime.eq(state)] for state in SCORE.STATES}}
            results.setdefault(calendar, {})[side] = {state: {"all_scores": rank.measure(book, observed),
                                                               "both_at_55": rank.measure(book.loc[book.probability.ge(TARGET)], observed)}
                                                     for state, book in by_state.items()}
        paid[side] = STUDY.settlement.records(runner, [*FIELDS, *PRIOR.PAYMENTS, "net_pct"])
    complete = all(all(row["net_pct"] is not None for row in rows) for rows in paid.values())
    holdouts_complete = complete and set(results) == set(PRIOR.CALENDARS[1:])
    passing = {side: [state for state in SCORE.STATES if holdouts_complete and all(
        items[side][state]["both_at_55"]["rank_2_passes_55_and_profit"]
        and items[side][state]["both_at_55"]["rank_2_improves_after_each_omission"] for items in results.values())]
               for side in universe.SIDE_HEADS}
    return {**report, "status": "settled" if complete else "incomplete_pricing", "reused_receipts": len(old),
            "funding_coverage": coverage, "settled_rank_2": paid, "heldout_results": results, "passes_both_calendars_by_regime": passing}


def run():
    raw = PRIOR.OUT.read_bytes()
    book = json.loads(raw)
    _, parent, _ = PRIOR.TOP.pairs.inputs(PRIOR.TOP.pairs.paper.PLAN)
    current = expanded.load(parent["metadata"])
    if (current is None or current["metadata"]["revision"] != book["expanded_revision"]
            or any(current["metadata"][key] != book[key] for key in universe.COSTS)):
        raise ValueError("Use the registered exact model and its original funded trading policy")
    sources = {"directional_sha256": sha256(raw).hexdigest(), "expanded_revision": current["metadata"]["revision"]}
    source = rescore.sealed_prices(book)
    held = source.loc[source.calendar.isin(PRIOR.CALENDARS[1:])]
    saved = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(book, held, sources, current["model"])
    if saved["sources"] != sources:
        raise ValueError("The old books cannot change after selecting the historical alternatives")
    if saved["status"] == "settled":
        if STUDY.proof_hash(saved["plan"]) != saved["plan_sha256"]:
            raise ValueError("Keep the previously settled runner-up manifest")
        print("Existing fully funded runner-up replay", saved["sample"], flush=True)
        return
    result = reconcile(saved, source, held)
    write_json(OUT, result)
    print("Runner-up replay", result["status"], result["funding_coverage"], result["passes_both_calendars_by_regime"], flush=True)


if __name__ == "__main__":
    run()
