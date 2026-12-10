"""Test a one-hour directional confirmation before a fixed four-hour hold."""
import argparse

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_transfer as transfer
from score_entry_binance_hourly_shadow import BUNDLE
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_confirmation.json"
WAIT = pd.Timedelta(hours=1)
CONTEXT = ("block_start", "market_regime", "verdict")


def confirmation_readback(bars, times):
    original = archive.candle_readback(bars, times)
    bars = bars.asfreq("1h")
    known = bars.volume.gt(0) & bars.open.gt(0) & bars.close.gt(0)
    clean = known.rolling(5).sum().shift(-5).eq(5)
    extra = pd.DataFrame({"confirmation_close": bars.close.where(known).shift(-1),
                          "delayed_fill": bars.open.shift(-2).where(clean),
                          "delayed_exit": bars.close.shift(-5).where(clean)}).reindex(times.rename("ts"))
    return original.join(extra)


def alternatives(base):
    same = base.dropna(subset=["confirmation_close", "delayed_fill", "delayed_exit"]).copy()
    direction = same.verdict.map({"LONG": 1, "SHORT": -1})
    sign_move = direction * (same.confirmation_close / same.fill_price - 1)
    _, delayed_result = entry_returns(same.verdict, same.delayed_fill, same.delayed_exit)
    delayed = same.assign(timestamp=same.timestamp + WAIT, complete_at=same.complete_at + WAIT, net_pct=delayed_result)
    return same, delayed, delayed.loc[sign_move.gt(0)]


def timing_options(rows):
    immediate, delayed, confirmed = alternatives(rows)
    return {"immediate": immediate, "wait_1h": delayed, "confirm_1h": confirmed}


def learn_timing(rows):
    choices = {}
    for (side, state), group in rows.groupby(["verdict", "market_regime"]):
        trials = timing_options(group)
        base = trials["immediate"]
        candidates = []
        for name in ("wait_1h", "confirm_1h"):
            sampled = trials[name]
            spaced = holdout.disjoint(sampled)
            months = sampled.block_start.unique()
            if len(spaced) < MIN_CALIBRATION or len(months) < 2 or not target_hit(sampled.net_pct) or not target_hit(spaced.net_pct):
                continue
            comparison = []
            for month in base.block_start.unique():
                revised = sampled.loc[sampled.block_start.ne(month), "net_pct"]
                original = base.loc[base.block_start.ne(month), "net_pct"]
                if not target_hit(revised) or revised.sum() <= original.sum():
                    break
                comparison.append(float(revised.sum() - original.sum()))
            if len(comparison) == base.block_start.nunique():
                candidates.append((min(comparison), float(sampled.net_pct.sum() - base.net_pct.sum()), name, len(sampled)))
        if candidates:
            worst, gain, name, count = max(candidates)
            choices.setdefault(side, {})[state] = {"timing": name, "calibration_trades": count,
                                                    "net_improvement_pct": gain, "worst_month_omitted_improvement_pct": worst}
    return choices


def timing_summary(rows):
    return {**archive.summary(rows), "one_position": archive.summary(holdout.disjoint(rows))}


def timing_attribution(rows):
    immediate, _, confirmed = alternatives(rows)
    same = immediate.loc[confirmed.index]
    _, later_entry_same_exit = entry_returns(same.verdict, same.delayed_fill, same.exit_price)
    entry_change = later_entry_same_exit - same.net_pct
    exit_change = confirmed.net_pct - later_entry_same_exit
    return {"confirmed_signals": len(same), "immediate_4h": observed_target(same.net_pct),
            "delayed_entry_original_exit": observed_target(later_entry_same_exit),
            "delayed_4h": observed_target(confirmed.net_pct), "entry_change_sum_pct": float(entry_change.sum()),
            "exit_change_sum_pct": float(exit_change.sum())}


def evaluate(rows, rules):
    trials = timing_options(rows)
    original, wait, confirmed = trials["immediate"], trials["wait_1h"], trials["confirm_1h"]
    fixed = []
    for (side, state), same in original.groupby(["verdict", "market_regime"]):
        chosen = rules.get(side, {}).get(state, {}).get("timing", "immediate")
        available = trials[chosen]
        fixed.append(available.loc[available.index.intersection(same.index)])
    selected = pd.concat(fixed) if fixed else original.iloc[:0]
    by_score = []
    for key, subset in confirmed.groupby(list(CONTEXT)):
        month, state, side = key
        peers = wait.loc[wait.block_start.eq(month) & wait.market_regime.eq(state) & wait.verdict.eq(side)]
        by_score.append(peers.sort_values(["probability", "timestamp", "ticker"], ascending=[False, True, True]).head(len(subset)))
    matched = pd.concat(by_score) if by_score else wait.iloc[:0]
    assert len(matched) == len(confirmed)
    return {"candidate_signals": len(rows), "same_quote_coverage": len(original),
            "timing_attribution_on_confirmed_signals": timing_attribution(rows),
            "policies": {name: timing_summary(series) for name, series in {
                **trials, "confirm_1h_immediate_reference": original.loc[confirmed.index],
                "wait_1h_at_same_count_ranked_by_signal_score": matched,
                "frozen_timing_by_state_and_direction": selected,
            }.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    bundle = joblib.load(BUNDLE)
    scores, coverage = {}, {}
    with threadpool_limits(limits=4):
        for year in (2024, 2025, 2026):
            panel = archive.archive_panel(year, forecast_path=holdout.FORECAST_2026 if year == 2026 else None,
                                          readback=confirmation_readback)
            frame, coverage[year] = archive.year_events(year, panel=panel)
            scores[year] = transfer.apply_calibration(archive.predict(frame, bundle["models"]), bundle["log_odds_shift"])
            if year < 2026:
                # Do not let the delayed fourth hour enter the following year's evaluation window.
                cutoff = pd.Timestamp(f"{year+1}-01-01")
                scores[year] = scores[year].loc[scores[year].complete_at.add(WAIT).lt(cutoff)]
            print(year, coverage[year]["settled_by_direction"], flush=True)
            del panel
    variants = {}
    for mode in ("all_strict_entry_edges", "fixed_55_entry_edges"):
        select = (lambda data: data.loc[data.probability.ge(TARGET)]) if mode == "fixed_55_entry_edges" else (lambda data: data)
        prior = select(pd.concat([scores[2024], scores[2025]], ignore_index=True))
        assert prior.complete_at.add(WAIT).lt(pd.Timestamp("2026-01-01")).all()
        learned = learn_timing(prior)
        variants[mode] = {"frozen_timing": learned,
                          "annual": {year: evaluate(select(scores[year]), learned) for year in (2024, 2025, 2026)}}
    write_json(OUTPUT, {
        "stage": "archive_research_only", "score_revision": bundle["revision"], "target_win_rate": TARGET,
        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "coverage": coverage,
        "protocol": "Use the same archived strict Binance USD verdict edges, including the frozen score-55 subset. Compare immediate next-open entry, entry one hour later, and entry one hour later only if the intervening completed candle moved in the original signal direction. Every trade holds four hours from its own fill, with identical fees and slippage. Restrict comparative accounting to events with complete quotes for both schedules. Compare confirmed trades to their own original entry and to delayed candidates selected by the original score at identical month, direction, and state counts. Freeze candidate timing choices using only complete 2024-2025 outcomes, requiring at least twelve nonoverlapping trades and 55 percent with positive net, including each omitted-month comparison against immediate timing. Apply the frozen choice to the 2026 archive and retain immediate timing where evidence is absent. One-position replay accepts the next highest-score signal available at its own fill. No orders or live settings were changed.",
        "variants": variants,
    })
    for name, outcome in variants.items():
        for year, summary in outcome["annual"].items():
            print(name, year, [(p, v["all"]["n"], v["all"]["wins"], round(v["all"]["sum_net_pct"], 2))
                               for p, v in summary["policies"].items()], flush=True)


if __name__ == "__main__":
    main()
