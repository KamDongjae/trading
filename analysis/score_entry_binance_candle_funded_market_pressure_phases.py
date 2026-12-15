"""Test fixed closed-hour pressure phases and prior-only entry vetoes."""
from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_funded_regime_transition_direction as phases
import score_entry_binance_candle_funded_top_sides_exits as latest
from score_entry_binance_candle_market_pressure import classify
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


TOP, STUDY = latest.top, latest.STUDY
OUT = TOP.OUT.with_stem("score_entry_binance_candle_funded_market_pressure_phases")
GROUP = ["market_regime", "verdict"]


def closed_pressure(tape, market):
    columns = ["market_state", "market_change_1h", "market_change_4h", "breadth_bias"]
    known = market[columns].copy()
    adjacent = known.index.to_series().diff().eq(phases.HOUR).rolling(4, min_periods=4).sum().eq(4)
    history = adjacent & known.breadth_bias.rolling(5, min_periods=5).count().eq(5)
    known["breadth_change_4h"] = known.breadth_bias.diff(4).where(history)
    rows = tape.join(known, on="signal_at", validate="many_to_one")
    same_regime = rows.market_state.eq(rows.market_regime)
    present = rows[["market_change_1h", "market_change_4h", "breadth_change_4h"]].notna().all(axis=1) & same_regime
    return rows.assign(pressure_phase=classify(rows, present))


def guards(rows):
    state = rows.pressure_phase
    return {"require_confirmed_trend": state.eq("trend_confirmed"), "require_recent_pressure":
            state.isin(["trend_confirmed", "reversal_pressure"]), "exclude_unconfirmed_trend":
            state.isin(["trend_confirmed", "reversal_pressure", "no_support"]), "require_reversal_pressure": state.eq("reversal_pressure")}


def measure(rows, selected):
    liquidity = TOP.PRIOR.model.payoff.liquidity
    report = liquidity.contrast(selected, liquidity.original_at_selected_counts(rows, selected))
    return {**report, "score_order": score_win_order(selected, "probability", ("cohort", "block_start")),
            "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(selected)}


def choose(prior):
    usable = prior.loc[prior.pressure_phase.ne("unknown")]
    accepted = []
    for name, eligibility in guards(usable).items():
        picked = usable.loc[eligibility]
        if not STUDY.frontier.robust_at_cost(picked) or not STUDY.concordance(picked)["ordering_supported"]:
            continue
        check = measure(usable, picked)
        worst = min(item["net_delta_pct"] for item in check["omit_each_month"].values())
        if check["delta_net_pct"] > 0. and worst >= 0.:
            accepted.append((worst, len(picked), name))
    return max(accepted)[-1] if accepted else None


def decide(prior, offered):
    selected, policy = [], []
    for (month, regime, side), candidates in offered.groupby(["block_start", *GROUP]):
        pool = STUDY.AUDIT.recent(prior.loc[prior.market_regime.eq(regime) & prior.verdict.eq(side)], month)
        rule = choose(pool)
        if rule is not None:
            selected.append(candidates.loc[guards(candidates)[rule]])
        policy.append({"month_kst": month.isoformat(), "market_regime": regime, "side": side, "rule": rule,
                       "prior_funded": len(pool), "last_settlement_kst": pool.complete_at.max().isoformat() if len(pool) else None})
    picks = pd.concat(selected).sort_values("timestamp") if selected else offered.iloc[:0]
    accounting = {"/".join(key): measure(group, picks.loc[picks.index.isin(group.index)])
                  for key, group in offered.groupby(GROUP)}
    return {"decisions": policy, "by_regime_side": accounting}


def results(rows):
    aggregate = {}
    for context, group in rows.groupby(GROUP):
        known = group.loc[group.pressure_phase.ne("unknown")]
        aggregate["/".join(context)] = {"offered": len(group), "aligned_archive_clock": len(known),
                                        "baseline": STUDY.AUDIT.quality(group),
                                        "phases": {name: STUDY.AUDIT.quality(items) for name, items in group.groupby("pressure_phase")},
                                        "guards": {name: measure(known, known.loc[passes]) for name, passes in guards(known).items()}}
    return aggregate


def run():
    base, prior, exits = (path.read_bytes() for path in (TOP.OUT, latest.earlier.prefill.OUT, latest.earlier.OUT))
    top_source = json.loads(base)
    settlements = TOP.PRIOR.model.JOINT.read_tapes()
    archive = settlements[0]
    tested, costs, refs = latest.holdings(top_source, prior, json.loads(exits), settlements=settlements)
    previous = archive.loc[archive.cohort.isin(TOP.PRIOR.model.ORIGIN.TRAIN)
                           & archive.signal_at.ge(TOP.PRIOR.model.ORIGIN.BEFORE_2025)
                           & (archive.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(TOP.PRIOR.CUTOFF)]
    p = previous.p_calibrated_long.where(previous.verdict.eq("LONG"), previous.p_calibrated_short)
    previous = previous.assign(probability=p).loc[p.ge(TARGET)]
    now = kst_now()
    market = phases.market_history(now)
    rated = closed_pressure(tested, market)
    previous = closed_pressure(previous, market)
    current = rated.loc[rated.source.eq("top_sides")]
    distant = rated.loc[rated.source.eq("disjoint_archive")]
    scopes = {"top_sides": current, "outside_recorded_windows": current.loc[current.cohort.eq("outside_recorded_windows")],
              "disjoint_archive": distant}
    write_json(OUT, {**costs, "observed_at_kst": now.isoformat(), "top_sides_sha256": sha256(base).hexdigest(),
                     "funded_sources": refs, "prior_period_positions": len(previous),
                     "results": {scope: results(rows) for scope, rows in scopes.items()},
                     "earlier_only": {scope: decide(previous, rows) for scope, rows in scopes.items()},
                     "protocol": ("Use the last fully closed market hour and four contiguous earlier hours from the registered breadth "
                                  "basket. A confirmed continuation requires the signed four-hour move, latest one-hour move, and "
                                  "four-hour breadth change to agree with the trade. A reversal requires the latter two to agree "
                                  "when the four-hour move does not. Diagnose remaining unconfirmed moves and require current regime "
                                  "agreement. Hold the original 55 score floor, fills and paid costs. Test static pressure guards "
                                  "and freeze adaptive vetoes from earlier 2025 outcomes before using them on 2026 clocks.")})
    print("Closed market pressure coverage", int(rated.pressure_phase.ne("unknown").sum()), "of", len(rated), flush=True)


if __name__ == "__main__":
    run()
