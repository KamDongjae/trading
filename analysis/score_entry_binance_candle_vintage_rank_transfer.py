"""Compare score cuts and causal score ranks across earlier funded Binance model vintages."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import score_entry_binance_candle_regime_episode_replay as episodes
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, SEVERITY, ARCHIVE = episodes.REF, episodes.STUDY, episodes.SEVERITY, episodes.ARCHIVE
RESULTS = episodes.OUT.parent
OUT = episodes.OUT.with_stem("score_entry_binance_candle_vintage_rank_transfer")
TIMING = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
BOOKS = {"2022": ("verification/binance_2022_signed_direction_replay_2026-12-16.json", "orders", "plan"),
         "2023": ("verification/binance_december_2023_four_hour_replay.json", "settled_orders", "sealed_plan"),
         "2024": ("score_entry_binance_candle_funded_regime_payoff_2024.json", "settled_orders", "sealed_orders"),
         "paired": ("score_entry_binance_candle_funded_directional_calibration.json", "settled_choices", "sealed_choices"),
         "rare_2025": ("score_entry_binance_candle_funded_extreme_direction_pair_training.json", "settled_training_choices", "plan")}
TERMS = {"fee_per_side": .0004, "slippage_per_side": .007, "entry_delay_minutes": 5, "hold_minutes": 240}
GRIDS = {"absolute_probability": (.45, .50, TARGET, .60), "prior_score_rank": (.50, .65, .80, .90)}
SIGNALS = {"absolute_probability": "probability", "prior_score_rank": "causal_rank"}
MODES = ("fixed_55", *GRIDS)
WINDOW = pd.Timedelta(days=180)


def source_books():
    docs, digests = {}, {}
    for key, (filename, paid, sealed) in BOOKS.items():
        raw = (RESULTS / filename).read_bytes()
        document = json.loads(raw)
        digest = document.get("seal_sha256") or document.get("sealed_plan_sha256")
        if (document["status"] not in ("settled", "funded_historical_replay") or any(document[field] != TERMS[field] for field in TIMING)
                or STUDY.proof_hash(document[sealed]) != digest):
            raise ValueError(f"The funded vintage seal or exact execution costs differ in {filename}")
        docs[key] = document[paid]
        digests[filename] = sha256(raw).hexdigest()
    return docs, digests


def as_book(rows, source):
    data = REF.PARSE(pd.DataFrame(rows))
    if "p_long" not in data:
        data = data.assign(p_long=data.p_calibrated_long, p_short=data.p_calibrated_short)
    if "probability" not in data:
        data = data.assign(probability=data.confidence)
    if "signed_strength" not in data:
        data["signed_strength"] = np.nan
    long = data.verdict.eq("LONG")
    cash = data.long_net_pct.where(long, data.short_net_pct)
    exact = np.isfinite(data[["long_net_pct", "short_net_pct", "long_funding_pct", "net_pct"]]).all(axis=1)
    if (not np.allclose(cash.loc[exact], data.net_pct.loc[exact], rtol=0., atol=1.e-8)
            or not np.allclose(data.p_long.where(long, data.p_short), data.probability, rtol=0., atol=1.e-10)
            or not data.p_long.between(0., 1.).all() or not data.p_short.between(0., 1.).all()):
        raise ValueError(f"The reported funded payoff and selected-side score must reproduce in {source}")
    fee, slip = TERMS["fee_per_side"], TERMS["slippage_per_side"]
    ratio = (1. + fee + (data.long_net_pct - data.long_funding_pct) / 100.) * (1. + slip) / ((1. - slip) * (1. - fee))
    coherent = long.eq(data.p_long.ge(data.p_short))
    coherent &= data.signed_strength.isna() | long.eq(data.signed_strength.ge(0.))
    price_hit = long.eq(ratio.gt(1.)) & ratio.sub(1.).abs().gt(1.e-10)
    return data.assign(stream=source, exact=exact, score_side_aligned=coherent, direction_hit=price_hit,
                       available_at=data.complete_at + STUDY.AUDIT.SETTLEMENT_LAG)


def historical_rows(docs):
    books = [as_book(docs[key], key) for key in ("2022", "2023", "2024")]
    special = as_book([row for rows in docs["rare_2025"].values() for row in rows], "paired_2025")
    overlap = special[REF.WINDOW].drop_duplicates()
    regular = as_book([row for key, rows in docs["paired"].items() if key.startswith("prior_2025/") for row in rows], "paired_2025")
    regular = REF.TOP.balanced.without_overlap(regular, overlap)
    books.extend([regular, special])
    for name in ("earlier_2026", "disjoint_2026"):
        group = [row for key, rows in docs["paired"].items() if key.startswith(f"{name}/") for row in rows]
        books.append(as_book(group, name))
    history = pd.concat(books, ignore_index=True).sort_values(["signal_at", "verdict", "contract"]).reset_index(drop=True)
    if (history.duplicated(["signal_at", "verdict"]).any() or history[REF.WINDOW].drop_duplicates().pipe(
            lambda rows: rows.timestamp.shift(-1).lt(rows.complete_at).any())
            or not history.timestamp.eq(history.signal_at + STUDY.ROTATION.ENTRY).all()
            or not history.complete_at.eq(history.timestamp + STUDY.ROTATION.HOLD).all()):
        raise ValueError("Books require no duplicate side per clock, no overlapping four-hour windows, and identical timing")
    return history


def causal_ranks(eligible):
    result = pd.Series(np.nan, index=eligible.index)
    for _, rows in eligible.groupby(["stream", "verdict"], sort=False):
        scores = rows.probability.to_numpy()
        states = rows.market_regime.to_numpy()
        for i, row in enumerate(rows.itertuples()):
            start = rows.signal_at.searchsorted(row.signal_at - WINDOW, side="left")
            window = scores[start:i]
            context = window[states[start:i] == row.market_regime]
            prior = context if len(context) >= MIN_CALIBRATION else window
            if len(prior) >= MIN_CALIBRATION:
                result.loc[row.Index] = (np.count_nonzero(prior < row.probability) + .5 * np.count_nonzero(prior == row.probability) + .5) / (len(prior) + 1.)
    return eligible.assign(causal_rank=result)


def qualify(sample):
    net = observed_target(sample.net_pct)
    if len(sample) < MIN_CALIBRATION or not net["meets_55_and_positive_net_in_this_sample"]:
        return None
    months = sample.block_start.unique()
    if len(months) < MIN_CONFIRMATION_MONTHS:
        return None
    trimmed = observed_target(sample.net_pct.drop(sample.net_pct.idxmax()))
    omissions = [observed_target(sample.loc[sample.block_start.ne(month), "net_pct"]) for month in months]
    if not trimmed["meets_55_and_positive_net_in_this_sample"] or not all(row["meets_55_and_positive_net_in_this_sample"] for row in omissions):
        return None
    return {"n": len(sample), "win_pct": net["win_pct"], "worst_omission_mean_net_pct": min(row["mean_net_pct"] for row in omissions)}


def train_cuts(rows):
    cells = {(state, side): rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)] for state in ARCHIVE.policy.REGIMES for side in ("LONG", "SHORT")}
    out = {}
    for mode, cuts in GRIDS.items():
        out[mode] = {}
        field = SIGNALS[mode]
        for (state, side), context in cells.items():
            options = [{"cut": cut, **proof} for cut in cuts if (proof := qualify(context.loc[context[field].ge(cut)])) is not None]
            out[mode][f"{state}/{side}"] = max(options, key=lambda rule: (rule["worst_omission_mean_net_pct"], rule["n"], -rule["cut"]), default=None)
    return out


def picks(rows, mode, rules):
    if mode == "fixed_55":
        selected = rows.loc[rows.probability.ge(TARGET)]
        metric = selected.probability
    else:
        field = SIGNALS[mode]
        cuts = (rows.market_regime + "/" + rows.verdict).map({key: rule["cut"] for key, rule in rules[mode].items() if rule is not None})
        allowed = rows[field].ge(cuts)
        selected = rows.loc[allowed]
        metric = selected[field] - cuts.loc[allowed]
    return selected.assign(priority=metric)


def outcome(rows):
    paid = observed_target(rows.net_pct)
    without_best = observed_target(rows.net_pct.drop(rows.net_pct.idxmax())) if len(rows) else observed_target(rows.net_pct)
    return {"paid": paid, "without_best_trade": without_best, "actual_price_hits": int(rows.direction_hit.sum()),
            "months": rows.block_start.nunique(), "qualifies": qualify(rows) is not None}


def match_counts(pool, selected):
    indices = []
    for (month, state), target in selected.groupby(["block_start", "market_regime"]):
        available = pool.loc[pool.block_start.eq(month) & pool.market_regime.eq(state)]
        clocks = available.pivot(index="signal_at", columns="verdict", values="probability")
        slots = target.verdict.sort_values().tolist()
        scores = clocks.reindex(columns=slots).fillna(-1.).to_numpy().T
        match, column = linear_sum_assignment(scores, maximize=True)
        if len(match) != len(slots) or (scores[match, column] < 0.).any():
            raise ValueError("The original score must fill the same month and side targets without repeating a clock")
        identities = pd.MultiIndex.from_arrays([clocks.index[column], [slots[i] for i in match]])
        lookup = available.reset_index().set_index(["signal_at", "verdict"])["index"]
        indices.extend(lookup.loc[identities])
    reference = pool.loc[indices]
    if not reference.signal_at.is_unique:
        raise ValueError("A same-count control may only use one contract per four-hour clock")
    return SEVERITY.robust_comparison(reference, selected)


def evaluate(rows, rules):
    scopes = {"all": rows}
    scopes.update({f"{state}/{side}": group for (state, side), group in rows.groupby(["market_regime", "verdict"])})
    result = {}
    for mode in MODES:
        proposed = picks(rows, mode, rules)
        chosen = STUDY.AUDIT.BOOK(proposed.sort_values(["signal_at", "priority", "contract"], ascending=[True, False, True])
                                 .drop_duplicates("signal_at").assign(probability=lambda frame: frame.priority))
        matches = match_counts(rows, chosen)
        result[mode] = {"portfolio": outcome(chosen), "same_count": matches,
                        "by_context": {key: outcome(proposed.loc[proposed.index.intersection(group.index)]) for key, group in scopes.items() if key != "all"}}
    return result


def run():
    docs, hashes = source_books()
    rows = historical_rows(docs)
    ranked = causal_ranks(rows.loc[rows.score_side_aligned])
    eligible = ranked.loc[ranked.exact]
    results = {}
    for year in range(2023, 2027):
        first = pd.Timestamp(year, 1, 1)
        earlier = eligible.loc[eligible.available_at.lt(first)]
        later = eligible.loc[eligible.signal_at.dt.year.eq(year)]
        rules = train_cuts(earlier)
        results[str(year)] = {"fit_before_kst": first.isoformat(), "latest_earlier_settlement_kst": earlier.available_at.max().isoformat(),
                              "training_labels": len(earlier), "test_labels": len(later), "score_ranks_available": int(later.causal_rank.notna().sum()),
                              "frozen_rules": rules, "outcomes": evaluate(later, rules)}
    coverage = {str(year): {"all_forecasts": len(group), "exact": int(group.exact.sum()), "score_side_aligned": int(group.score_side_aligned.sum()),
                           "explicit_strength_available": int(group.signed_strength.notna().sum()),
                           "explicit_strength_conflicts": int((group.signed_strength.notna() & group.verdict.eq("LONG").ne(group.signed_strength.ge(0.))).sum()),
                           "by_context": {f"{state}/{side}": int(len(rows)) for (state, side), rows in group.groupby(["market_regime", "verdict"]).groups.items()}}
                for year, group in rows.groupby(rows.signal_at.dt.year)}
    portable = {mode: [f"{state}/{side}" for state in ARCHIVE.policy.REGIMES for side in ("LONG", "SHORT") if all(
        results[year]["outcomes"][mode]["by_context"].get(f"{state}/{side}", {}).get("qualifies", False) for year in ("2025", "2026"))]
                for mode in MODES}
    evidence = {"coverage": coverage, "annual_walk": results, "contexts_qualifying_in_both_2025_and_2026": portable}
    write_json(OUT, {**TERMS, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                    "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": "Transport earlier paid-score entry criteria across archived "
                    "forecast model vintages. Compute ranks from preceding same-model scores only, and lock each year's regime/side cutoff using earlier "
                    "settled cashflows. Hold one portfolio position at a time and compare equal monthly, market and side trade counts. Older books with "
                    "explicit signed-strength conflicts or unverified funding are excluded from the policy fit. This is retrospective, not new forward proof."})
    for year, report in results.items():
        print(year, report["training_labels"], report["test_labels"], {mode: (data["portfolio"]["paid"]["wins"], data["portfolio"]["paid"]["n"],
              data["portfolio"]["paid"]["mean_net_pct"]) for mode, data in report["outcomes"].items()}, flush=True)
    print("Regime/side contexts meeting both years", portable, flush=True)


if __name__ == "__main__":
    run()
