"""Test older exact payouts as training evidence for the nominated direction."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_2025_label_training as older
import score_entry_binance_candle_funded_nomination_calibration as nomination
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import read_json, write_json


MONTH, ADMISSION, AUDIT, CAL, SCORE = nomination.month_rank, nomination.ADMISSION, nomination.AUDIT, nomination.CAL, nomination.SCORE
OUT = nomination.OUT.with_stem("score_entry_binance_candle_funded_direction_training_window")
PARENT = nomination.PARENT
METHODS = ("nominated_only", "with_external_2025", "with_2024_and_external_2025")
FIELDS = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime", "contract", *older.FEATURES]
PAYOUTS = ["long_net", "short_net"]
KEYS = ["signal_at", "contract"]
HISTORICAL_WEIGHT = .5
DIRECTION_BLEND = .5


def archived_training(source):
    settings, sources, _, _, pool = SCORE.study_data()
    if any(settings[key] != source[key] for key in ("revision", *SCORE.COSTS)):
        raise ValueError("The training extension must preserve the registered cost and horizon")
    settled_review = read_json(older.earlier.OUT)
    if settled_review["status"] != "settled" or any(settled_review[key] != settings[key] for key in ("revision", *SCORE.COSTS)):
        raise ValueError("The dated supplemental review must verify the same settings")
    # Only the sealed payouts transfer. Their original score fit is attested by the dated reference.
    tape, receipt = older.earlier.additional_paid(settings, sources, settled_review["fit"])
    if receipt != settled_review["additional_2025_seed"]:
        raise ValueError("The supplemental cashflows must match their separately settled archive receipt")
    extra = SCORE.STUDY.FRESH.score_features(tape, tape.iloc[:0], since=SCORE.REPLAY.BEFORE_2025)
    identity = pd.MultiIndex.from_frame(tape[[*KEYS, "timestamp", "complete_at"]])
    recovered = pd.MultiIndex.from_frame(extra[[*KEYS, "timestamp", "complete_at"]])
    if (len(extra) != len(tape) or not recovered.is_unique or not identity.isin(recovered).all()
            or not np.isfinite(extra[older.FEATURES]).all(axis=None)):
        raise ValueError("Every sealed funded contract needs a complete and dated closed-hour feature row")
    eligible = pool[FIELDS + PAYOUTS].assign(selection_basis="registered_prior")
    extra = extra[FIELDS + PAYOUTS + ["selection_basis"]]
    combined = pd.concat([eligible, extra], ignore_index=True)
    training_source = np.where(combined.signal_at.dt.year.eq(2024), "external_2024", "external_2025")
    return combined.assign(training_source=training_source), {**sources, "unrecorded_2025": receipt,
                                                               "sealed_2025_selection_fit": settled_review["fit"]["fit_before_2025"]}


def merge_training(primary, external):
    base = primary.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    base = base[FIELDS + PAYOUTS].assign(training_source="nominated_2025", selection_basis="nominated")
    mixed = pd.concat([base, external], ignore_index=True)
    overlaps = mixed.loc[mixed.duplicated(KEYS, keep=False)]
    if len(overlaps):
        grouped = overlaps.groupby(KEYS)[PAYOUTS]
        if (grouped.max() - grouped.min()).gt(1.e-8).any(axis=None):
            raise ValueError("A repeated funded contract has conflicting cashflows")
    return mixed.drop_duplicates(KEYS, ignore_index=True)


def weights(rows):
    initial = weighted_windows(rows)
    eligible = rows.training_source.ne("nominated_2025")
    inverse = np.where(rows.selection_basis.eq("low_score_check"), 4., 1.)
    reweighted = initial * inverse
    mass = initial.groupby(rows.training_source).transform("sum")
    adjusted_mass = reweighted.groupby(rows.training_source).transform("sum")
    return initial.where(~eligible, HISTORICAL_WEIGHT * reweighted * mass / adjusted_mass)


def training_sets(known, external, cutoff):
    mature = AUDIT.recent(external, cutoff)
    # Keep the earlier year so its effect is tested separately from the 2025 extension.
    older_rows = external.loc[external.signal_at.dt.year.eq(2024) &
                              external.complete_at.add(AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    prior = pd.concat([mature.loc[mature.training_source.eq("external_2025")], older_rows], ignore_index=True)
    training = merge_training(known, prior)
    return (training.loc[training.training_source.eq("nominated_2025")],
            training.loc[training.training_source.ne("external_2024")], training)


def project(known, external, offered, cutoff):
    history = training_sets(known, external, cutoff)
    offered_features = SCORE.design(offered, by_regime=True)
    movement = offered.calibrated_long + offered.calibrated_short
    base_long = offered.calibrated_long.div(movement.where(movement.gt(0.))).fillna(.5)
    forecasts, proofs = {}, {}
    for method, rows in zip(METHODS, history, strict=True):
        training_features = SCORE.design(rows, by_regime=True)
        decisive = rows[PAYOUTS].gt(0.).any(axis=1)
        labels = rows.loc[decisive, "long_net"].gt(0.)
        model = SCORE.binary_fit(training_features.loc[decisive], labels, weights(rows).loc[decisive])
        long = (1. - DIRECTION_BLEND) * base_long + DIRECTION_BLEND * model.predict_proba(offered_features)[:, 1]
        forecasts[method] = CAL.actions(offered.assign(calibrated_long=movement * long, calibrated_short=movement * (1. - long)))
        proofs[method] = {**SCORE.fit_receipt(rows, cutoff), "source_counts": rows.training_source.value_counts().to_dict(),
                         "decisive_count": int(decisive.sum())}
    return forecasts, proofs


def walk(actions, external):
    picked, reference = nomination.build_book(actions)
    slices, receipts = [], {}
    for month, offered in picked.groupby("block_start", sort=True):
        known = AUDIT.recent(picked, month)
        if nomination.readiness(known):
            rates, fit = project(known, external, offered, month)
            slices.append({**{name: rows.loc[rows.block_start.eq(month)] for name, rows in reference.items()}, **rates})
            receipts[month.isoformat()] = fit
    if not slices:
        raise ValueError("The training comparison requires earlier out-of-time directional forecasts")
    return picked, {name: pd.concat([part[name] for part in slices], ignore_index=True) for name in slices[0]}, receipts


def compare(books, method, state, cut):
    proof = nomination.compare(books, method, state, cut)
    if method in METHODS[1:]:
        comparable = nomination.compare({**books, "fixed": books["nominated_only"]}, method, state, cut)
        return {**proof, "versus_nominated_only": comparable,
                "passes_both_comparisons": proof["passes_55_profit_and_direction_order"] and comparable["passes_55_profit_and_direction_order"]}
    return proof


def choose_rules(replay):
    rules = {}
    for state in SCORE.STATES:
        choices = []
        for method in METHODS[1:]:
            for cut in CAL.contract.pair.CUTS:
                proof = compare(replay, method, state, cut)
                if proof["passes_both_comparisons"]:
                    parent = proof["equal_count_vs_parent"]["net_delta_by_month_omission"]
                    only = proof["versus_nominated_only"]["equal_count_vs_parent"]["net_delta_by_month_omission"]
                    choices.append((min(*parent.values(), *only.values()), proof["paid"]["n"], -cut, method))
        if choices:
            _, _, neg_cut, method = max(choices)
            rules[state] = {"method": method, "cut": -neg_cut}
    return rules


def run():
    previous = read_json(nomination.OUT)
    with threadpool_limits(limits=1):
        external, archive_receipts = archived_training(previous)
    print("Dated supplemental positions reconciled", external.training_source.value_counts().to_dict(), flush=True)
    source, hashes, upstream, earlier, held = ADMISSION.archive.priced_books()
    windows = held[["calendar", "signal_at", "timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("The direction training experiment requires distinct 2026 four-hour test windows")
    if previous["sources"] != hashes:
        raise ValueError("The scored portfolio must keep the same exact paid outcomes")
    with threadpool_limits(limits=1):
        training, prior, upstream_folds = MONTH.prior_forecasts(earlier)
        known, replay, folds = walk(prior[PARENT], external)
        rules = choose_rules(replay)
        print("Pre-2026 expanded direction rules", rules, flush=True)
        fitted, _ = MONTH.fit(training)
        calendars = {}
        for calendar, group in held.groupby("calendar"):
            parent = CAL.actions(ADMISSION.apply_recalibration(ADMISSION.snapshot(earlier, group), fitted[PARENT]))
            chosen, reference = nomination.build_book(parent)
            rated, fit = project(known, external, chosen, SCORE.REPLAY.BEFORE_2026)
            books = {**reference, **rated}
            result = {}
            for state in ("all", *SCORE.STATES):
                row = {name: compare(books, name, state, TARGET) for name in ("fixed", *METHODS)}
                expected = previous["by_calendar"][calendar][state]["fixed"]["paid"]
                if not all(np.isclose(row["fixed"]["paid"][key], expected[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                    raise ValueError("The nominated control must reproduce unmodified paid returns")
                if state in rules:
                    row["prior_rule"] = compare(books, state=state, **rules[state])
                result[state] = row
            calendars[calendar] = result
            print(calendar, {name: result["all"][name]["paid"]["win_pct"] for name in METHODS}, flush=True)
    passed = [state for state in rules if all(book[state]["prior_rule"]["passes_both_comparisons"] for book in calendars.values())]
    keys = ("revision", "expanded_revision", *ADMISSION.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "additional_receipts": archive_receipts, "upstream_fit": upstream, "upstream_folds": upstream_folds,
                     "training_window_folds": folds, "training_windows": fit, "rules_from_2025": rules,
                     "by_calendar": calendars, "passes_both_calendars_by_regime": passed})
    print("Alternate training windows passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
