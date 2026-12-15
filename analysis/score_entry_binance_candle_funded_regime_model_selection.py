"""Choose the Binance score and entry cutoff by regime using prior paid outcomes."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_cost_frontier as frontier
from score_entry_binance_candle_funded_score_order_gate import concordance
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ORIGIN, CALIBRATION, AUDIT = frontier.origin, frontier.calibration, frontier.AUDIT
OUT = frontier.OUT.with_stem("score_entry_binance_candle_funded_regime_model_selection")
INCUMBENT = "origin_regime_offset"
MODELS = ("uncalibrated", *ORIGIN.MODELS)
GROUPS = ["cohort", "block_start", "market_regime"]


def load_scores():
    ledger, costs, references = ORIGIN.inputs()
    raw = ORIGIN.OUT.read_bytes()
    report = json.loads(raw)
    if report["source_sha256"] != references or any(report[k] != v for k, v in costs.items()):
        raise ValueError("Model selection requires the original closed, funded orders and their matched scores")
    frames = {"uncalibrated": CALIBRATION.published_scores(ledger, ledger.move_probability, ledger.long_given_move)}
    for method in ORIGIN.MODELS:
        proof = report["chronology"][method]["fit"]
        for record in proof:
            cutoff, month = (pd.Timestamp(record[key]) for key in ("trained_before_kst", "month_kst"))
            last = record["latest_prior_exit_kst"]
            if cutoff > month or (last is not None and pd.Timestamp(last) >= cutoff):
                raise ValueError(f"{method} uses information beyond its forecast cutoff")
        frozen = pd.DataFrame(report["predictions"][method])
        frozen["signal_at"] = pd.to_datetime(frozen.signal_at, format="ISO8601")
        prices = ledger.merge(frozen, on=frontier.KEYS, how="left", validate="one_to_one", suffixes=("", "_reported"))
        up, down = prices.p_calibrated_long, prices.p_calibrated_short
        side = np.where(up.ge(down), "LONG", "SHORT")
        payout = prices.long_net.where(side == "LONG", prices.short_net)
        if (len(frozen) != len(prices) or not (prices.market_regime == prices.market_regime_reported).all()
                or not (prices.origin == prices.origin_reported).all() or not (side == prices.verdict).all()
                or not np.allclose(np.maximum(up, down), prices.probability, atol=1e-12, rtol=0.)
                or not np.allclose(payout, prices.net_pct, atol=1e-9, rtol=0.)):
            raise ValueError(f"{method} must retain its original directions, scores and paid returns")
        frames[method] = ledger.assign(probability=np.maximum(up, down), verdict=side, net_pct=payout)
    return {name: rows.assign(method=name) for name, rows in frames.items()}, costs, sha256(raw).hexdigest()


def history_at(frames, cutoff):
    return {name: AUDIT.recent(rows.loc[rows.cohort.isin(ORIGIN.TRAIN)], cutoff) for name, rows in frames.items()}


def candidate_rule(rows):
    if len(rows) < MIN_CALIBRATION:
        return {"offered": len(rows), "months": rows.block_start.nunique(), "rule": None}
    order = concordance(rows, ("verdict",))
    rule = CALIBRATION.volatility.choose_cut(rows, order_context=("verdict",)) if order["ordering_supported"] else None
    return {"offered": len(rows), "months": rows.block_start.nunique(), "prior_score_order": order, "rule": rule}


def select_rules(frames, cutoff):
    previous = history_at(frames, cutoff)
    last_exit = previous[INCUMBENT].complete_at.max()
    regimes = {}
    for state in CALIBRATION.STATES:
        tested = {name: candidate_rule(rows.loc[rows.market_regime.eq(state)]) for name, rows in previous.items()}
        eligible = [(name, entry["rule"]) for name, entry in tested.items() if entry["rule"] is not None]
        best = max(eligible, key=lambda item: (item[1]["worst_month_out_net_pct"], item[1]["n"]), default=None)
        regimes[state] = {"candidate_models": tested,
                          "incumbent_only": {"model": INCUMBENT, **tested[INCUMBENT]["rule"]} if tested[INCUMBENT]["rule"] else None,
                          "select_model": {"model": best[0], **best[1]} if best else None}
    return {"cutoff_kst": cutoff.isoformat(), "latest_eligible_exit_kst": last_exit.isoformat() if pd.notna(last_exit) else None,
            "regimes": regimes}


def apply_rules(frames, sample, receipts, metric):
    offered, chosen = [], []
    for (month, state), batch in sample.groupby(["block_start", "market_regime"]):
        choice = receipts[month]["regimes"][state][metric]
        if choice:
            rated = frames[choice["model"]].loc[batch.index]
            offered.append(rated)
            chosen.append(rated.loc[rated.probability.ge(choice["cut"])])
    empty = sample.iloc[:0]
    return tuple(pd.concat(parts).sort_values("timestamp") if parts else empty for parts in (offered, chosen))


def same_count(offers, selected):
    # Each archive row owns its four-hour clock. Preserve the cell counts even when the models choose different sides.
    quotas = selected.groupby(GROUPS).size().rename("wanted")
    sorted_offers = offers.sort_values(["probability", "timestamp"], ascending=[False, True]).join(quotas, on=GROUPS)
    control = sorted_offers.loc[sorted_offers.groupby(GROUPS).cumcount().lt(sorted_offers.wanted)]
    if len(control) != len(selected):
        raise ValueError("Equal-count comparison must retain every cohort, month and regime quota")
    return control


def outcome(rows):
    return {"financial": AUDIT.quality(rows), "robust_55_and_profit": frontier.robust_at_cost(rows),
            "ranking": concordance(rows, ("verdict", "method"))}


def evaluate(sample, offered, selected):
    baseline = same_count(sample, selected)
    result = {"selected": outcome(selected), "incumbent_same_counts": outcome(baseline),
              "incumbent_same_clocks": outcome(sample.loc[selected.index]), "offered_scores": outcome(offered)["ranking"],
              "selected_net_delta_pct": float(selected.net_pct.sum() - baseline.net_pct.sum()),
              "selected_losses_avoided": int(baseline.net_pct.le(0.).sum() - selected.net_pct.le(0.).sum())}
    return result


def regime_results(sample, offered, selected):
    return {state: evaluate(sample.loc[sample.market_regime.eq(state)], offered.loc[offered.market_regime.eq(state)],
                            selected.loc[selected.market_regime.eq(state)]) for state in CALIBRATION.STATES}


def run():
    frames, costs, digest = load_scores()
    base = frames[INCUMBENT]
    held_2025 = base.loc[base.cohort.isin(ORIGIN.new_year.NEW.values())]
    held_2026 = base.loc[base.signal_at.ge(ORIGIN.BEFORE_2026)]
    samples = {"independent_2025": held_2025,
               "independent_2026": held_2026.loc[held_2026.cohort.isin(frontier.INDEPENDENT)],
               "separate_2026": held_2026.loc[held_2026.cohort.eq(CALIBRATION.TRANSFER)]}
    frozen = {boundary: select_rules(frames, boundary) for boundary in (ORIGIN.BEFORE_2025, ORIGIN.BEFORE_2026)}
    monthly = {month: select_rules(frames, month) for month in sorted(held_2026.block_start.unique())}
    results = {}
    for label, sample in samples.items():
        year = ORIGIN.BEFORE_2025 if label.endswith("2025") else ORIGIN.BEFORE_2026
        frozen_months = dict.fromkeys(sample.block_start.unique(), frozen[year])
        policies = {"fixed_55": (sample, sample.loc[sample.probability.ge(TARGET)]),
                    "frozen_cut_only": apply_rules(frames, sample, frozen_months, "incumbent_only"),
                    "frozen_model_and_cut": apply_rules(frames, sample, frozen_months, "select_model")}
        if year == ORIGIN.BEFORE_2026:
            policies["monthly_model_and_cut"] = apply_rules(frames, sample, monthly, "select_model")
        results[label] = {"policies": {name: {"all": evaluate(sample, offered, selected),
                                              "regimes": regime_results(sample, offered, selected)}
                                        for name, (offered, selected) in policies.items()},
                          "fixed_floor_by_model_and_regime": {
                              method: regime_results(sample, rows.loc[sample.index], rows.loc[sample.index].loc[lambda x: x.probability.ge(TARGET)])
                              for method, rows in frames.items()},
                          "offered_exact_clocks": len(sample)}
        print(label, {name: (len(selected), int(selected.net_pct.gt(0.).sum()), round(selected.net_pct.sum(), 3))
                      for name, (_, selected) in policies.items()}, flush=True)
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "source_forecast_sha256": digest,
                     "fixed_score_and_realized_win_floor": TARGET, "exact_scored_clocks": len(base), "results": results,
                     "prior_rules_frozen": list(frozen.values()), "prior_rules_by_month": list(monthly.values()),
                     "protocol": ("Evaluate score order within each month, regime and direction. Choose from one uncalibrated and four "
                                  "previously frozen source and regime probability models. Admit a score cutoff only where earlier funded "
                                  "orders support score order, positive net return and at least 55 percent realized wins after month and "
                                  "largest-win omissions. Rank qualified models by worst month-out net return. Certify from named training "
                                  "cohorts with known exits only, either before the year or monthly on the independent 2026 replay. Preserve "
                                  "the original fills and funded costs. Match trade counts over cohort, month and regime; also compare the "
                                  "incumbent directions on the exact selected clocks.")})


if __name__ == "__main__":
    run()
