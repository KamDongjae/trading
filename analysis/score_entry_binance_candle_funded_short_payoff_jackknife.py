"""Grade short entry gates using earlier conditional payoffs and one-month sensitivity."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_causal_tail as tail
from score_entry_binance_candle_funding_balanced_holdout import without_overlap
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT, COSTS = tail.AUDIT, tail.COSTS
OUT = tail.OUT.with_stem("score_entry_binance_candle_funded_short_payoff_jackknife")
TEST = tail.TEST
MIN_OUTCOME = 4
MIN_PRIOR_MONTHS = 3


def before_features(rows, location, refs):
    if rows.empty:
        return rows.assign(log_atr=np.nan)
    hashes = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    pieces = []
    keys = ["signal_at", "contract"]
    for year, group in rows.groupby(rows.signal_at.dt.year):
        raw = AUDIT.realized.overlap.cached_proposals(location, year, hashes)["proposals"]
        lookup = raw[keys + ["atr_pct"]].merge(group[keys], on=keys, how="inner", validate="many_to_one")
        merged = group.merge(lookup.drop_duplicates(), on=keys, how="left", validate="one_to_one")
        if not merged.atr_pct.gt(0.).all():
            raise ValueError("Each settled SHORT must match a pre-entry volatility estimate on its original contract")
        pieces.append(merged.assign(log_atr=np.log(merged.atr_pct)))
    return pd.concat(pieces, ignore_index=True)


def average_amount(history, weights, *, wins):
    good = history.net_pct.gt(0.).eq(wins)
    values = history.net_pct.loc[good].abs().to_numpy()
    if len(values) < MIN_OUTCOME:
        return np.nan
    existing = weights[good.to_numpy()]
    # Keep a small pooled contribution when the local regime/volatility cell is sparse.
    return float((existing @ values + MIN_OUTCOME * values.mean()) / (existing.sum() + MIN_OUTCOME))


def required_win_rates(history, upcoming):
    eligible = history.loc[history.net_pct.notna()]
    months = sorted(eligible.block_start.unique())
    if len(months) < MIN_PRIOR_MONTHS:
        return upcoming.assign(mean_break_even=np.nan, jackknife_break_even=np.nan)
    notes = []
    for clock in upcoming.itertuples():
        score_distance = (eligible.probability - clock.probability) / .10
        atr_distance = (eligible.log_atr - clock.log_atr) / .50
        weights = np.exp(-.5 * (score_distance ** 2 + atr_distance ** 2)) * np.where(eligible.market_regime.eq(clock.market_regime), 1., .25)
        samples = [np.ones(len(eligible), dtype=bool), *[eligible.block_start.ne(month).to_numpy() for month in months]]
        rates = []
        for visible in samples:
            settled, kernel = eligible.loc[visible], weights[visible]
            gain = average_amount(settled, kernel, wins=True)
            loss = average_amount(settled, kernel, wins=False)
            rates.append(loss / (gain + loss) if np.isfinite(gain + loss) and gain + loss > 0. else np.nan)
        notes.append((rates[0], max(rates) if np.isfinite(rates).all() else np.nan))
    result = pd.DataFrame(notes, index=upcoming.index, columns=["mean_break_even", "jackknife_break_even"])
    return upcoming.join(result, validate="one_to_one")


def score(history, held, *, frozen):
    if held.empty:
        return held.assign(mean_break_even=np.nan, jackknife_break_even=np.nan), []
    predictions, receipts = [], []
    for month, upcoming in held.groupby("block_start", sort=True):
        before = TEST if frozen else month
        past = AUDIT.recent(history, before)
        predictions.append(required_win_rates(past, upcoming))
        receipts.append({"month_kst": month.isoformat(), "boundary_kst": before.isoformat(), "known_slots": len(past),
                         "latest_known_exit_kst": past.complete_at.max().isoformat() if len(past) else None})
    return pd.concat(predictions, ignore_index=True), receipts


def matching_count(book, chosen):
    keys = ["block_start", "market_regime"]
    quotas = chosen.groupby(keys).size()
    ranked = book.sort_values(["probability", "signal_at", "ticker"], ascending=[False, True, True])
    count = quotas.reindex(pd.MultiIndex.from_frame(ranked[keys])).fillna(0).to_numpy()
    top = ranked.loc[ranked.groupby(keys).cumcount().to_numpy() < count]
    if not top.groupby(keys).size().equals(quotas):
        raise ValueError("The raw score comparison must use the same number of trades in each month and regime")
    return top


def results(scored):
    report = {}
    for model in ("mean_break_even", "jackknife_break_even"):
        accepted = scored.loc[scored.probability.gt(scored[model])]
        reference = matching_count(scored, accepted)
        result = tail.compare(accepted, scored)
        loss = result["result"]["verified"]["losses"]
        delta = float(accepted.net_pct.sum() - reference.net_pct.sum())
        report[model] = {"requires_supported_estimate": int(scored[model].notna().sum()),
                         "result": result, "same_count_raw_rank": AUDIT.quality(reference),
                         "same_count_delta_pct": delta,
                         "same_count_loss_count_delta": int(loss - reference.net_pct.le(0.).sum()),
                         "same_count_delta_omitting_each_month_pct": {month.isoformat(): float(
                             accepted.loc[accepted.block_start.ne(month), "net_pct"].sum()
                             - reference.loc[reference.block_start.ne(month), "net_pct"].sum())
                             for month in sorted(accepted.block_start.unique())},
                         "fitted_break_even_median_pct": float(100. * scored[model].median()) if scored[model].notna().any() else None,
                         "same_regime_score_order": score_win_order(scored.assign(edge=scored.probability - scored[model]),
                                                                    "edge", ("block_start", "market_regime"))}
    return report


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    published = json.loads(tail.OUT.read_bytes())
    if published["references"] != refs:
        raise ValueError("The payoff comparison must retain the verified ranked SHORT ledger")
    raw = ledger.loc[ledger.verdict.eq("SHORT") & ledger.probability.ge(TARGET)]
    adjusted, _ = AUDIT.forecast(ledger, "probability")
    selected = AUDIT.execute(adjusted.loc[adjusted.calibrated.ge(TARGET)], "calibrated")
    original = selected.loc[selected.verdict.eq("SHORT") & selected.probability.ge(TARGET)]
    shortlist = original.loc[original.signal_at.ge(TEST)]
    if AUDIT.quality(shortlist) != published["results"]["raw_55"]["result"]:
        raise ValueError("The original 2026 high-score calendar must reproduce before testing a payoff gate")
    distinct = AUDIT.execute(without_overlap(raw.loc[raw.signal_at.ge(TEST)], selected[["timestamp", "complete_at"]]), "probability")
    history = before_features(AUDIT.execute(raw, "probability"), args.expanded_cache, refs)
    reports = {}
    for label, book in (("known_high_score_calendar", shortlist), ("separate_raw_score_calendar", distinct)):
        held = before_features(book, args.expanded_cache, refs)
        reports[label] = {"raw_55": COSTS.robust(held), "signal_clocks_kst": held.signal_at.map(pd.Timestamp.isoformat).tolist(), "fits": {}}
        for timing, frozen in (("pre_2026", True), ("monthly", False)):
            updated, history_receipts = score(history, held, frozen=frozen)
            reports[label]["fits"][timing] = {"options": results(updated), "earlier_outcome_receipts": history_receipts}
    earlier = before_features(original.loc[original.signal_at.dt.year.eq(2025)], args.expanded_cache, refs)
    predicted, receipts = score(history, earlier, frozen=False)
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "results": reports, "earlier_time_ordered_2025": {"raw_55": COSTS.robust(earlier),
                                                                      "options": results(predicted), "earlier_outcome_receipts": receipts},
                     "protocol": ("Keep the raw 55% win floor and original side, cost and four-hour position. "
                         "Estimate conditional gain and loss using already settled SHORT outcomes with similar pre-entry ATR and scores, "
                         "favor matching market conditions, and shrink toward side-wide means. Compare ordinary and worst-one-month-out "
                         "breakeven probabilities. Hold out the 2026 high-score calendar and test a separate booked raw-score calendar "
                         "that never overlaps it. Also compare the same number of trades ordered purely by the original score.")})
    print("2026 SHORT clocks", len(shortlist), "and", len(distinct), "on disjoint calendars", flush=True)


if __name__ == "__main__":
    main(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
