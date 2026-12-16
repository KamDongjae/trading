"""Price sub-threshold Binance LONG candidates and test earlier-only score corrections."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_fresh_holds as fresh
import score_entry_binance_candle_direction_confidence as confidence
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, STUDY, REF = confidence.BASE, confidence.STUDY, confidence.REF
ARCHIVE, REPLAY, cross = confidence.ARCHIVE, confidence.replay, fresh.cross
OUT = fresh.OUT.with_stem("score_entry_binance_candle_cross_section_long_coverage")
CACHE = OUT.parent / ".cache/binance_cross_section_long_coverage_receipts.json"
STATES = ("up", "surge")
EXTRA_CLOCKS = 24
MODELS = ("registered", "existing_calibration", "expanded_calibration", "expanded_with_other_nominee")
LONG_DIAGNOSTIC_CUTS = (.40, .45, .50)
FIELDS = [*cross.FIELDS, "forecast_origin"]


def inputs():
    original, hashes = confidence.training_book()
    family, _, terms, _ = ARCHIVE.sources()
    annual = json.loads(BASE.history.OUT.read_bytes())
    material = fresh.OUT.read_bytes()
    previous = json.loads(material)
    if (any(previous[k] != v for k, v in terms.items()) or previous["status"] != "settled"
            or STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]
            or STUDY.proof_hash(previous["evidence"]) != previous["evidence_sha256"]):
        raise ValueError("Use the settled independent calendar and the same archived score and four-hour costs")
    historical = pd.concat(BASE.history.check_plan(annual).values(), ignore_index=True)
    held = REF.PARSE(pd.DataFrame(previous["plan"]["forecasts"]))
    held = held.loc[held.market_regime.isin(STATES)].copy()
    if len(REF.TOP.balanced.without_overlap(held, family[REF.WINDOW].drop_duplicates())) != len(held):
        raise ValueError("New bullish-market candidates must remain outside all earlier model comparison holds")
    refs = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    return original, family, historical, held, previous, terms, {
        **hashes, fresh.OUT.name: sha256(material).hexdigest(), **{p.name: sha256(p.read_bytes()).hexdigest() for p in refs}}


def selection(historical, original, held):
    # Choose clocks with a real, below-calibration-floor native LONG offer.
    bullish = historical.loc[historical.market_regime.isin(STATES)]
    proposals = bullish.loc[bullish.verdict.eq("LONG") & bullish.probability.lt(BASE.FLOOR)]
    cuts, coverage = REF.TOP.balanced.sample_clocks(proposals, original[REF.WINDOW].drop_duplicates(),
        per_state=EXTRA_CLOCKS, salt="binance-long-below-calibration-up-and-surge-v1")
    earlier = bullish.loc[bullish.signal_at.isin(cuts)].sort_values(REF.KEYS)
    if not len(earlier) or not len(held) or not (earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("The added price labels must mature before the independent calendar")
    return {"earlier": cross.RECORD(earlier, cross.FIELDS), "held": cross.RECORD(held.sort_values(REF.KEYS), cross.FIELDS),
            "earlier_clock_availability": coverage}


def price_labels(book, receipts):
    rows = book.merge(receipts, on=REF.KEYS, how="left", validate="one_to_one")
    long = rows.verdict.eq("LONG")
    return rows.assign(net_pct=rows.long_net_pct.where(long, rows.short_net_pct),
                       direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)))


def anchors(book, context):
    rows = REPLAY.attach_prior(book)
    if context.duplicated(["signal_at", "verdict"]).any():
        raise ValueError("Use the sealed leader from each side for the paired comparison")
    other = context[["signal_at", "verdict", "price_up_probability", "probability"]].rename(
        columns={"price_up_probability": "other_up", "probability": "other_funded"})
    other = other.assign(verdict=other.verdict.map({"LONG": "SHORT", "SHORT": "LONG"}))
    rows = rows.merge(other, on=["signal_at", "verdict"], how="left", validate="many_to_one")
    direction = rows.price_up_probability.where(rows.verdict.eq("LONG"), rows.price_down_probability)
    return rows.assign(original_hurdle=rows.probability.div(direction), forecast_origin=rows.verdict)


def pair_design(rows, use_peer):
    context = confidence.direction_design(rows, "fixed_slope")
    if not use_peer:
        return context
    supported = rows.other_up.notna()
    return np.column_stack([context, supported.astype(float), (2. * rows.other_up - 1.).fillna(0.),
                            (rows.other_funded - .5).fillna(0.), (rows.original_up_nonflat - rows.other_up).fillna(0.)])


def fit_and_forecast(known, expanded, offered):
    fits = {}
    for mode, prior, peer in ((MODELS[1], known, False), (MODELS[2], expanded, False), (MODELS[3], expanded, True)):
        moving = prior.loc[prior.price_sign.ne(0.)]
        weights = BASE.regularized_adjustment(moving, moving.price_sign.gt(0.), "original_up_nonflat", peer,
                                              design_matrix=pair_design)
        fits[mode] = (weights, confidence.fit_costs(moving))
    result = {"registered": offered}
    for mode, fitted in fits.items():
        # Receipts are used only during scoring evaluation, never when computing these forecasts.
        rated = confidence.rate(offered, ({mode: fitted[0]}, fitted[1]),
                                price_design=lambda rows, _: pair_design(rows, mode == MODELS[3]))[mode]
        result[mode] = rated
    return result


def diagnostics(rows):
    long = rows.loc[rows.verdict.eq("LONG")]
    funded = long.long_net_pct.notna()
    agrees = funded & long.price_sign.gt(0.)
    price_qualified = long.price_up_probability.ge(TARGET)
    return {"clocks": rows.signal_at.nunique(), "long_nominated": len(long),
            "price_up_probability_at_55": int(price_qualified.sum()),
            "physical_up_hits_among_longs": int(agrees.sum()),
            "physical_up_hits_losing_after_costs": int((agrees & long.long_net_pct.le(0.)).sum()),
            "funded_if_using_price_probability_alone_at_55": observed_target(long.loc[funded & price_qualified, "long_net_pct"]),
            "below_55_diagnostic": {f"{cut:.2f}": observed_target(REPLAY.entries(long, cut).net_pct.dropna())
                                    for cut in LONG_DIAGNOSTIC_CUTS},
            "long_score_at_55": int(long.probability.ge(TARGET).sum()),
            "long_at_55": fresh.profiles(REPLAY.entries(long)),
            "all_verified_native_or_aligned_longs": observed_target(long.loc[funded, "long_net_pct"]),
            "clock_has_any_profitable_long_among_verified_nominees": int(rows.groupby("signal_at").long_net_pct.max().gt(0.).sum())}


def review(rows, forecast):
    profiles = {}
    scopes = {"all": rows, **{state: rows.loc[rows.market_regime.eq(state)] for state in confidence.REGIMES}}
    for scope, view in scopes.items():
        quote = {name: priced.loc[priced.signal_at.isin(view.signal_at)] for name, priced in forecast.items()}
        old = quote["registered"].loc[lambda row: row.verdict.eq("LONG")].set_index("signal_at", drop=False)
        profiles[scope] = panel = {}
        for name, rated in quote.items():
            chosen = REPLAY.entries(rated.loc[rated.verdict.eq("LONG")])
            matched = chosen.loc[chosen.signal_at.isin(old.index) & chosen.net_pct.notna()]
            matched = matched.loc[matched.signal_at.map(old.net_pct).notna()]
            fixed = old.loc[matched.signal_at]
            if fixed.signal_at.tolist() != matched.signal_at.tolist():
                raise ValueError("A changed LONG nomination must match the original exact clock when evaluated at equal size")
            panel[name] = {**diagnostics(rated), "same_clock_comparison": REPLAY.robust_comparison(fixed, matched),
                           "long_admissions_without_priced_native_long": len(chosen) - len(matched),
                           "long_admissions_from_original_short": int(chosen.forecast_origin.eq("SHORT").sum())}
    return profiles


def main():
    original, discovery, historical, held, previous, terms, hashes = inputs()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else {**terms, "sources": hashes,
        "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(),
        "plan": selection(historical, original, held), "scope": (
            "Expand the 2025 exact fit with bullish and surge clocks where the registered LONG nominee was below the calibration "
            "floor. Freeze 2026 forecasts before requesting new receipts on the separate family hold windows. Compare verified "
            "upward price probability, funded LONG admissions at 55 points, and matched original LONG contracts on the same clocks. "
            "The historical discovery book is also scored across all five regimes.")}
    if report["status"] == "sealed_before_pricing" and "seal_sha256" not in report:
        report["seal_sha256"] = STUDY.proof_hash(report["plan"])
        write_json(OUT, report)
    plan = report["plan"]
    if (report["sources"] != hashes or any(report[k] != v for k, v in terms.items())
            or STUDY.proof_hash(plan) != report["seal_sha256"]):
        raise ValueError("Do not change the candidate lists after requesting outcome receipts")
    early, unpriced = (REF.PARSE(pd.DataFrame(plan[key])) for key in ("earlier", "held"))
    carried = report.get("earlier_exact_receipts", [])
    quotes, early_coverage, gained = cross.depth.price_plans(report, {"earlier": early}, carried, all_choices=True, cache=CACHE)
    report = {**report, "earlier_exact_receipts": [*carried, *gained], "earlier_funding_coverage": early_coverage}
    if early_coverage["missing_exact"]:
        write_json(OUT, {**report, "status": "incomplete_earlier_pricing"})
        raise ValueError(f"{early_coverage['missing_exact']} earlier candidate receipts remain missing")
    older = anchors(original, historical)
    extra = anchors(price_labels(early, quotes).dropna(subset=["long_net_pct", "short_net_pct", "price_sign"]), historical)
    expanded = pd.concat([older, extra], ignore_index=True)
    if expanded.duplicated(REF.KEYS).any() or not (expanded.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("Fit only from distinct exact outcomes known before the 2026 forecast")
    offered = anchors(unpriced, unpriced).assign(price_sign=np.nan, long_net_pct=np.nan, short_net_pct=np.nan, net_pct=np.nan)
    with threadpool_limits(limits=2):
        forecast = fit_and_forecast(older, expanded, offered)
        earlier_comparison = fit_and_forecast(older, expanded, anchors(discovery, discovery))
    forecasts = {name: cross.RECORD(rows, FIELDS) for name, rows in forecast.items()}
    if "forecast_sha256" in report and STUDY.proof_hash(forecasts) != report["forecast_sha256"]:
        raise ValueError("Reproduce the frozen forecasts before requesting holdout outcomes")
    report = {**report, "status": "forecasts_sealed_before_independent_pricing", "forecasts": forecasts,
              "forecast_sha256": STUDY.proof_hash(forecasts)}
    write_json(OUT, report)
    available = {tuple(row[key] for key in REF.KEYS): row for source in
                 (previous["new_exact_receipts"], report.get("held_exact_receipts", [])) for row in source}
    held_quotes, held_coverage, new = cross.depth.price_plans(report, {"held": unpriced}, list(available.values()),
                                                             all_choices=True, cache=CACHE)
    settled = {name: price_labels(rows.drop(columns=["price_sign", "long_net_pct", "short_net_pct", "net_pct", "direction_hit"],
                                           errors="ignore"), held_quotes) for name, rows in forecast.items()}
    evidence = {"existing_fit_rows": len(older), "additional_fit_rows": len(extra), "independent_nominee_rows": len(unpriced),
                "independent": review(unpriced, settled), "earlier_2026_comparison": review(discovery, earlier_comparison)}
    for row in new:
        available[tuple(row[key] for key in REF.KEYS)] = row
    required = set(map(tuple, unpriced[REF.KEYS].astype({"signal_at": str}).to_numpy()))
    held_exact = [row for row in available.values()
                  if (str(pd.Timestamp(row["signal_at"])), row["contract"]) in required]
    write_json(OUT, {**report, "status": "incomplete_pricing" if early_coverage["missing_exact"] or held_coverage["missing_exact"]
        else "historical_validation", "held_exact_receipts": held_exact, "held_funding_coverage": held_coverage,
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})
    for scope in STATES:
        print(scope, {name: (row["long_nominated"], row["price_up_probability_at_55"], row["long_score_at_55"],
                             row["long_at_55"]["paid"]["wins"], row["long_at_55"]["paid"]["n"])
                      for name, row in evidence["independent"][scope].items()}, flush=True)


if __name__ == "__main__":
    main()
