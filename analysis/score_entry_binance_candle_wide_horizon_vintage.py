"""Compare fixed annual Binance model vintages on exact four-hour outcomes."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_wide_horizon_extension as extension
import score_entry_binance_candle_wide_horizon_paper as paper
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


WIDE, PREVIOUS = extension.WIDE, extension.followup
REF, STUDY, CROSS, REPLAY = extension.REF, extension.STUDY, extension.CROSS, extension.REPLAY
OUT = WIDE.OUT.with_stem("score_entry_binance_candle_wide_horizon_vintage")
EARLY, CUTOFF = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-10-01")
OLD, CURRENT, BLEND, AGREEMENT = "wide_2024", "wide_2025", "equal_price_blend", "same_side_conservative"
CONTROL = extension.CONTROL


def earlier_nominees(rows):
    # Some 2025 windows reserved one nominee on each side. Use the higher score issued at the clock.
    return (rows.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
            .drop_duplicates("signal_at").assign(cohort="exact_2025"))


def sources():
    before, _, previous, carried, terms, source_hashes, _, _, _ = extension.inputs()
    extension_bytes = extension.OUT.read_bytes()
    later = json.loads(extension_bytes)
    if (later["sources"] != source_hashes or later["status"] != "historical_validation"
            or STUDY.proof_hash(later["plan"]) != later["seal_sha256"]
            or STUDY.proof_hash(later["evidence"]) != later["evidence_sha256"]):
        raise ValueError("Use the frozen 2026 extension and its exact settlements")
    older, older_sources = WIDE.replay.confidence.training_book()
    main, _, _, _ = WIDE.replay.archive.source_book()
    receipts = PREVIOUS.DEPTH.leaders.receipt_rows([*carried, *later["new_exact_receipts"]])
    agreement = receipts.groupby(REF.KEYS)[PREVIOUS.PAID]
    if ((agreement.max() - agreement.min()).abs() > 1.e-8).any(axis=None):
        raise ValueError("Settled contracts must agree on the same costs and funding")
    unique = receipts.drop_duplicates(REF.KEYS)
    past = earlier_nominees(older)
    parts = [past, main]
    for name, record in (("reserved_followup", previous["plan"]["forecasts"]["registered_leader"][CONTROL]),
                         ("unused_extension", later["plan"]["forecasts"][CONTROL])):
        offers = REF.PARSE(pd.DataFrame(record)).assign(cohort=name)
        parts.append(extension.paid_books({CONTROL: offers}, unique)[CONTROL])
    all_rows = pd.concat(parts, ignore_index=True).sort_values("signal_at", ignore_index=True)
    if (not all_rows.signal_at.is_unique or all_rows.timestamp.shift(-1).lt(all_rows.complete_at).any()
            or all_rows[["long_net_pct", "short_net_pct", "price_sign"]].isna().any(axis=None)
            or not all_rows.signal_at.ge(pd.Timestamp("2025-01-01")).all()):
        raise ValueError("Compare one previously sealed contract per independent four-hour window")
    parent = registration.load()["metadata"]
    current = paper.load(parent)
    if (not current or current["metadata"]["source_sha256"][WIDE.OUT.name] != source_hashes[WIDE.OUT.name]
            or current["metadata"]["source_sha256"][extension.OUT.name] != sha256(extension_bytes).hexdigest()
            or pd.Timestamp(before["wide_fit"]["latest_24h_label_kst"]) >= WIDE.replay.START):
        raise ValueError("Use the same model vintage already registered for fresh paper observation")
    manifest = {**source_hashes, **older_sources, extension.OUT.name: sha256(extension_bytes).hexdigest(),
                paper.RECEIPT.name: sha256(paper.RECEIPT.read_bytes()).hexdigest()}
    return all_rows, current, terms, manifest, len(older) - len(past)


def directional_prices(plan, features):
    values = features[plan["features"]].astype("float32")
    down, _, up = plan["price_model"].predict_proba(values).T
    costs = {side: fitted.predict_proba(values)[:, 1] for side, fitted in plan["cost_models"].items()}
    return pd.DataFrame({"up": up, "down": down, "long_net_win": up * costs["LONG"],
                         "short_net_win": down * costs["SHORT"]}, index=features.index)


def choose(rows, prices, eligible=True):
    long = prices.up.ge(prices.down)
    return rows.assign(verdict=np.where(long, "LONG", "SHORT"), price_up_probability=prices.up,
        price_down_probability=prices.down, signed_strength=prices.up - prices.down,
        probability=prices.long_net_win.where(long, prices.short_net_win), passes_loss_gate=eligible,
        direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)), net_pct=rows.long_net_pct.where(long, rows.short_net_pct))


def pairs(rows, older, current):
    blend = (older + current) / 2.
    agreements = older.up.ge(older.down).eq(current.up.ge(current.down))
    guarded = blend.assign(long_net_win=np.minimum(older.long_net_win, current.long_net_win),
                           short_net_win=np.minimum(older.short_net_win, current.short_net_win))
    return {OLD: choose(rows, older), CURRENT: choose(rows, current), BLEND: choose(rows, blend),
            AGREEMENT: choose(rows, guarded, agreements)}


def summarize(base, forecasts, *, separate):
    held = forecasts[separate]
    checks = {}
    for name, rows in forecasts.items():
        matched = held.loc[rows.index]
        evidence = WIDE.summarize(base.loc[rows.index], rows, matched, matched)
        evidence.pop("matched_vs_exact_4h")
        against_vintage = evidence.pop("matched_vs_narrow_4h")
        if separate == CURRENT:
            evidence["matched_vs_wide_2025"] = against_vintage
        evidence["stability_at_55"] = PREVIOUS.fresh.profiles(REPLAY.entries(rows.loc[rows.passes_loss_gate]))
        checks[name] = evidence
    return checks


def fit_once(source, current, terms, hashes, extra_nominees):
    panel, hourly_hashes, candidates = WIDE.build_panel(WIDE.replay.HISTORY, start=EARLY, fit_before=CUTOFF)
    earliest_ready = panel.clock.min()
    final_label = panel.clock.max() + 24 * WIDE.HOUR
    rows, offer_hashes = WIDE.replay.attach(source)
    prior = rows.loc[rows.cohort.eq("exact_2025")]
    held = rows.loc[rows.signal_at.ge(WIDE.replay.START)]
    if len(rows) != len(source) or prior.empty or held.empty or not final_label < CUTOFF < prior.signal_at.min():
        raise ValueError("Preserve the complete funded calendars and strict early model boundary")
    with threadpool_limits(limits=2):
        prices, costs, _ = WIDE.fit_panel(panel, widths=(4,), fit_payoff=False)
        older = {"price_model": prices[4], "cost_models": costs, "features": WIDE.INPUTS}
        first = {OLD: choose(prior, directional_prices(older, prior))}
        forecasts = pairs(held, directional_prices(older, held), directional_prices(current, held))
    fields = [*REF.KEYS, "market_regime", "cohort", "verdict", "price_up_probability", "price_down_probability", "signed_strength", "probability", "passes_loss_gate"]
    plan = {"older_2025_test": CROSS.RECORD(first[OLD], fields), **{name: CROSS.RECORD(trial, fields) for name, trial in forecasts.items()}}
    return {**terms, "sources": hashes, "older_fit": {"declared_start_kst": EARLY.isoformat(), "first_training_clock_kst": earliest_ready.isoformat(),
            "last_24h_label_kst": final_label.isoformat(), "before_kst": CUTOFF.isoformat(), "rows": len(panel),
            "clock_count": int(panel.clock.nunique()), "ticker_count": int(panel.ticker.nunique()), "ranked_before_quote_checks": candidates},
        "current_model_revision": current["metadata"]["revision"], "extra_2025_nominees_on_the_same_clock": extra_nominees,
        "training_hourly_sha256": hourly_hashes, "offer_hourly_sha256": offer_hashes,
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}


def main():
    source, current, terms, hashes, extra_nominees = sources()
    if OUT.exists():
        sealed = json.loads(OUT.read_bytes())
        if (sealed["sources"] != hashes or sealed["current_model_revision"] != current["metadata"]["revision"]
                or STUDY.proof_hash(sealed["plan"]) != sealed["seal_sha256"] or any(sealed[key] != value for key, value in terms.items())):
            raise ValueError("Keep the original frozen vintages and forecast scores when refreshing evidence")
    else:
        sealed = fit_once(source, current, terms, hashes, extra_nominees)
    prior = source.loc[source.cohort.eq("exact_2025")]
    held = source.loc[source.signal_at.ge(WIDE.replay.START)]
    first = {OLD: WIDE.rate_plan(sealed["plan"]["older_2025_test"], prior, REF.KEYS)}
    forecasts = {name: WIDE.rate_plan(sealed["plan"][name], held, REF.KEYS) for name in (OLD, CURRENT, BLEND, AGREEMENT)}
    older_outcomes = summarize(prior, first, separate=OLD)
    outcomes = {"all_2026": summarize(held, forecasts, separate=CURRENT)}
    for calendar, sample in held.groupby("cohort"):
        outcomes[calendar] = summarize(sample, {name: rows.loc[sample.index] for name, rows in forecasts.items()}, separate=CURRENT)
    by_context = {f"{state}/{side}": summarize(held.loc[anchor.index], {name: rows.loc[anchor.index] for name, rows in forecasts.items()}, separate=CURRENT)
                  for (state, side), anchor in forecasts[AGREEMENT].loc[forecasts[AGREEMENT].passes_loss_gate].groupby(["market_regime", "verdict"])}
    candidates_2026 = {name: REPLAY.admission_frames(held, predicted.loc[predicted.passes_loss_gate]) for name, predicted in forecasts.items()}
    adaptive = {calendar: WIDE.replay.archive.PARENT.walk.observe(candidates_2026, calendar, cross_calendar=True,
                                                                  cuts=WIDE.replay.archive.PARENT.policy.CUTS)
                for calendar in ("reserved_followup", "unused_extension")}
    evidence = {"exact_2025": older_outcomes, "exact_2026": outcomes, "agreement_by_regime_and_side": by_context, "six_hour_rules": adaptive}
    write_json(OUT, {**sealed, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})
    for scope, results in [("exact_2025", older_outcomes), *outcomes.items()]:
        for name, row in results.items():
            paid = row["admitted_at_55"]
            print(scope, name, row["price_hits"], "/", row["nominees"], "price hits;", paid["wins"], "/", paid["n"],
                  "paid wins;", round(paid["sum_net_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
