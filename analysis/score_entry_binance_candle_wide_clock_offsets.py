"""Compare equal-width training grids on the same exact funded four-hour positions."""

from hashlib import sha256
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from register_binance_wide_vintage_consensus_paper import match
import score_entry_binance_candle_wide_horizon_vintage as vintage
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


WIDE, REF, STUDY, CROSS, REPLAY = vintage.WIDE, vintage.REF, vintage.STUDY, vintage.CROSS, vintage.REPLAY
OUT = vintage.OUT.with_stem("score_entry_binance_candle_wide_clock_offsets")
BASE = vintage.CURRENT
OFFSETS = (1, 2, 3)
BY_CLOCK = "train_on_matching_offset"
MIX = "mean_of_four_offsets"


def clock_offers(data, by_offset):
    if set(by_offset) != {0, *OFFSETS} or any(not data.index.equals(row.index) for row in by_offset.values()):
        raise ValueError("All four models must score the original contracts in the same order")
    offsets = data.signal_at.dt.hour % 4
    same_offset = pd.concat([row.loc[offsets.eq(offset)] for offset, row in by_offset.items()]).reindex(data.index)
    averaged = sum(by_offset.values()) / len(by_offset)
    return {BASE: vintage.choose(data, by_offset[0]),
            **{f"training_offset_{offset}": vintage.choose(data, by_offset[offset]) for offset in OFFSETS},
            BY_CLOCK: vintage.choose(data, same_offset), MIX: vintage.choose(data, averaged)}


def fit_models(held, baseline):
    # Each model gets one 4h expiry window per clock; inputs are comparable across grids.
    panel, file_hashes, priced_before_filters = WIDE.build_panel(WIDE.replay.HISTORY, phases=OFFSETS)
    decoded, features = WIDE.replay.attach(held)
    if not decoded.index.equals(held.index):
        raise ValueError("Hourly archive inputs must cover every original position at its own signal")
    scopes = panel.groupby(panel.clock.dt.hour % 4)
    if set(scopes.groups) != set(OFFSETS):
        raise ValueError("Preserve each pre-2026 training grid")
    models = {0: vintage.directional_prices(baseline, decoded)}
    fit_counts = {}
    for offset, subset in scopes:
        training_clocks = subset.clock.drop_duplicates().sort_values()
        if training_clocks.diff().dropna().lt(4 * WIDE.HOUR).any():
            raise ValueError("An individual learner must use only independent four-hour intervals")
        with threadpool_limits(limits=2):
            prices, cost, _ = WIDE.fit_panel(subset, widths=(4,), fit_payoff=False)
            models[int(offset)] = vintage.directional_prices({"features": WIDE.INPUTS, "price_model": prices[4], "cost_models": cost}, decoded)
        fit_counts[str(offset)] = {"rows": len(subset), "clocks": len(training_clocks), "tickers": int(subset.ticker.nunique()),
                                   "latest_24h_label_kst": (training_clocks.iat[-1] + 24 * WIDE.HOUR).isoformat()}
        print("Fitted offset", offset, fit_counts[str(offset)], flush=True)
    return clock_offers(decoded, models), fit_counts, file_hashes, features, priced_before_filters


def main():
    source, baseline, terms, fingerprints, _ = vintage.sources()
    old_bytes = vintage.OUT.read_bytes()
    previous = json.loads(old_bytes)
    if (previous["status"] != "historical_validation" or previous["sources"] != fingerprints
            or previous["current_model_revision"] != baseline["metadata"]["revision"]
            or STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]
            or STUDY.proof_hash(previous["evidence"]) != previous["evidence_sha256"]
            or any(previous[key] != value for key, value in terms.items())):
        raise ValueError("Test the four training grids on the original vintages and identical priced opportunities")
    held = source.loc[source.signal_at.ge(WIDE.replay.START)]
    manifest = {**fingerprints, vintage.OUT.name: sha256(old_bytes).hexdigest()}
    if OUT.is_file():
        sealed = json.loads(OUT.read_bytes())
        if (sealed["sources"] != manifest or any(sealed[key] != value for key, value in terms.items())
                or STUDY.proof_hash(sealed["plan"]) != sealed["seal_sha256"]
                or STUDY.proof_hash(sealed["evidence"]) != sealed["evidence_sha256"]):
            raise ValueError("An existing forecast grid can only be settled at its originally sealed terms")
        predictions = {name: WIDE.rate_plan(rows, held, REF.KEYS) for name, rows in sealed["plan"].items()}
    else:
        predictions, fits, archive, inputs, candidates = fit_models(held, baseline)
        fields = [*REF.KEYS, "market_regime", "cohort", "verdict", "price_up_probability", "price_down_probability",
                  "signed_strength", "probability", "passes_loss_gate"]
        plan = {name: CROSS.RECORD(rows, fields) for name, rows in predictions.items()}
        sealed = {**terms, "training_before_kst": WIDE.WIDE_END.isoformat(), "frozen_baseline_revision": baseline["metadata"]["revision"],
                  "sources": manifest, "training_hourly_sha256": archive, "held_hourly_sha256": inputs,
                  "training_ranked_before_quotes": candidates, "training_grids": fits,
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    match(predictions[BASE], previous["plan"][BASE])
    reference = predictions[BASE]["direction_hit"]
    phase = held.signal_at.dt.hour % 4
    groups = {"all": held, **dict(tuple(held.groupby("cohort")))}
    grids = {str(offset): frame for offset, frame in held.groupby(phase)}
    untouched_grid = held.loc[phase.eq(3) & held.cohort.eq("unused_extension")]
    groups["extension_offset_3"] = untouched_grid

    def evaluate(scopes):
        outputs = {}
        for name, rows in scopes.items():
            forecasts = {arm: entries.loc[rows.index] for arm, entries in predictions.items()}
            outcomes = vintage.summarize(rows, forecasts, separate=BASE)
            for arm, item in outcomes.items():
                direction = forecasts[arm]["direction_hit"]
                fixed = reference.loc[rows.index]
                item["price_misses_corrected_vs_base"] = int((direction & ~fixed).sum())
                item["price_hits_lost_vs_base"] = int((~direction & fixed).sum())
            outputs[name] = outcomes
        return outputs

    frames = {name: REPLAY.admission_frames(held, rows) for name, rows in predictions.items()}
    adaptive = {calendar: WIDE.replay.archive.PARENT.walk.observe(frames, calendar, cross_calendar=True,
                                                                   cuts=WIDE.replay.archive.PARENT.policy.CUTS)
                for calendar in ("reserved_followup", "unused_extension")}
    evidence = {"by_calendar": evaluate(groups), "by_evaluation_offset": evaluate(grids), "six_hour_rules": adaptive}
    write_json(OUT, {**sealed, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})
    for label, group in (("all", evidence["by_calendar"]["all"]), ("unused_extension", evidence["by_calendar"]["unused_extension"]),
                         ("signal_offset_3", evidence["by_evaluation_offset"]["3"])):
        for name, row in group.items():
            paid = row["admitted_at_55"]
            print(label, name, f'{row["price_hits"]}/{row["nominees"]} directions;', f'{paid["wins"]}/{paid["n"]} paid;',
                  f'{paid["sum_net_pct"]:+.3f}', flush=True)


if __name__ == "__main__":
    main()
