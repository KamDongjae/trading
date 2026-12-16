"""Select fresh USD-M directional candidates from the whole liquid cross-section."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_candidate_depth_price_replay as depth
import score_entry_binance_candle_funded_dense_direction as dense
from score_entry_context import FEE, SLIP
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, RECORD = depth.REF, depth.STUDY, depth.RECORD
OUT = REF.OUT.with_stem("score_entry_binance_candle_cross_section_direction")
RECEIPTS = OUT.parent / ".cache/binance_cross_section_direction_receipts.json"
START, VALIDATION = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
SIDES = ("LONG", "SHORT")
MARKET = ("breadth_bias", "avg_atr", "market_change_4h", "breadth_change_4h")
RELATIVE = ("relative4", "relative24", "log_turnover", "flow4", "trend_efficiency12")
FEATURES = (*dense.FEATURES, *MARKET, "trend_efficiency12", *(f"rank_{key}" for key in RELATIVE))
FIELDS = [*REF.CLOCK, "cohort", "contract", "ticker", "verdict", "probability", "price_up_probability", "price_down_probability"]
FLOORS = (.50, .525, TARGET, .575, .60)
DIAGNOSTIC_PER_MONTH = 8


def measurements(bars):
    changes = np.log(bars.close).diff()
    movement = changes.abs().rolling(12).sum().replace(0., np.nan)
    return (changes.rolling(12).sum() / movement).rename("trend_efficiency12").to_frame()


def design(rows, states):
    aligned = rows.join(states[["market_state", *MARKET]], on="signal_at", validate="many_to_one")
    if "market_regime" in aligned and not aligned.market_regime.eq(aligned.market_state).all():
        raise ValueError("Use the closed market regimes from the reserved calendar")
    ranks = aligned.groupby("signal_at")[list(RELATIVE)].rank(pct=True).add_prefix("rank_")
    return aligned.join(ranks).assign(market_regime=aligned.market_state.fillna("unknown"))


def model():
    return HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=18, min_samples_leaf=125,
                                         l2_regularization=10., early_stopping=False, random_state=41)


def fit(early, *, features=FEATURES, before=VALIDATION):
    inputs = early[list(features)].astype("float32")
    weights = 1. / early.groupby("signal_at").contract.transform("size")
    direction = np.sign(early.proxy_price_ratio.sub(1.).where(early.proxy_price_ratio.sub(1.).abs().gt(depth.RAW.FLAT_TOLERANCE), 0.))
    if set(direction) != {-1, 0, 1} or not early.complete_at.lt(before).all():
        raise ValueError("Use only candles completed before the training cutoff with observed price signs")
    price = model().fit(inputs, direction, sample_weight=weights / weights.mean())
    hurdle = {}
    for side, sign in zip(SIDES, (1, -1), strict=True):
        aligned = direction.eq(sign)
        sample_weight = weights.loc[aligned]
        hurdle[side] = model().fit(inputs.loc[aligned], early.loc[aligned, f"proxy_{side.lower()}_net"].gt(0.),
                                   sample_weight=sample_weight / sample_weight.mean())
    return price, hurdle


def rate_candidates(fitted, rows, *, features=FEATURES):
    price, hurdle = fitted
    inputs = rows[list(features)].astype("float32")
    down, _, up = price.predict_proba(inputs).T
    verdict = np.where(up >= down, "LONG", "SHORT")
    return rows.assign(verdict=verdict, price_up_probability=up, price_down_probability=down,
                         probability=np.where(up >= down, up * hurdle["LONG"].predict_proba(inputs)[:, 1],
                                              down * hurdle["SHORT"].predict_proba(inputs)[:, 1]))


def offer(fitted, rows):
    quality = rate_candidates(fitted, rows).sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    return {side: quality.loc[quality.verdict.eq(side)].drop_duplicates("signal_at") for side in SIDES}


def strongest_price_direction(rows, floor):
    eligible = rows.loc[rows.probability.ge(floor)]
    strength = eligible.price_up_probability.where(eligible.verdict.eq("LONG"), eligible.price_down_probability)
    return (eligible.assign(chosen_price_probability=strength)
            .sort_values(["signal_at", "chosen_price_probability", "probability", "contract"],
                         ascending=[True, False, False, True]).drop_duplicates(["signal_at", "verdict"]))


def stable_paid(rows, net):
    paid = observed_target(rows[net].dropna())
    months = sorted(rows.block_start.unique())
    omitted = {month.isoformat(): observed_target(rows.loc[rows.block_start.ne(month), net].dropna()) for month in months}
    stable = (paid["n"] == len(rows) >= MIN_CALIBRATION and len(months) >= MIN_CONFIRMATION_MONTHS
              and bool(paid["meets_55_and_positive_net_in_this_sample"])
              and all(item["meets_55_and_positive_net_in_this_sample"] for item in omitted.values()))
    return paid, omitted, stable


def tune(choices):
    diagnostics, rules = {}, {}
    for side, rows in choices.items():
        net = f"proxy_{side.lower()}_net"
        diagnostics[side], rules[side] = {}, {}
        for state in STATES:
            market = rows.loc[rows.market_regime.eq(state)]
            trials = {cut: stable_paid(market.loc[market.probability.ge(cut)], net) for cut in FLOORS if cut >= TARGET}
            qualified = [cut for cut, (_, _, stable) in trials.items() if stable]
            diagnostics[side][state] = {f"{cut:.3f}": {"funded_proxy": paid, "stable": stable}
                                         for cut, (paid, _, stable) in trials.items()}
            if qualified:
                rules[side][state] = max(qualified, key=lambda cut: trials[cut][0]["n"])
    return diagnostics, rules


def selection(choices, native):
    result = {}
    for side, rows in choices.items():
        anchor = native.loc[native[f"{side.lower()}_leader"]]
        paired = anchor.assign(verdict=side, probability=anchor.price_probability, price_up_probability=anchor.price_price_up_probability,
                               price_down_probability=anchor.price_price_down_probability)
        result[side] = {"wide": RECORD(rows.sort_values("signal_at"), FIELDS), "native": RECORD(paired.sort_values("signal_at"), FIELDS)}
    return result


def prepare(clocks, original, states, book, native):
    panel, _ = dense.closed_features(original.iloc[[-1]], label_from=START, label_before=REF.START,
                                     supplemental=measurements, include_price_ratio=True)
    panel = design(panel, states).assign(block_start=lambda rows: rows.signal_at.dt.to_period("M").dt.start_time)
    early = panel.loc[panel.complete_at.lt(VALIDATION)]
    check = panel.loc[panel.signal_at.ge(VALIDATION) & panel.complete_at.lt(REF.START)]
    if not (FEE == book["fee_per_side"] and SLIP == book["slippage_per_side"] and clocks.signal_at.min() >= REF.START):
        raise ValueError("Preserve trading costs and the training/validation/replay time boundary")
    print("Fitting with", len(early), "2024 contract clocks. Validating proxy on", len(check), "2025 contract clocks", flush=True)
    fitted = fit(early)
    prior_checks, rules = tune(offer(fitted, check))
    available = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=REF.START,
                                          supplemental=measurements)
    features = design(available, states).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    wide = offer(fitted, features)
    planned = selection(wide, native)
    return {"plan": planned, "seal_sha256": STUDY.proof_hash(planned), "prior_proxy_checks": prior_checks, "earlier_rules": rules,
            "training": {"features": FEATURES, "rows_2024": len(early), "latest_fit_exit_kst": early.complete_at.max().isoformat(),
                         "proxy_validation_rows_2025": len(check), "latest_proxy_exit_kst": check.complete_at.max().isoformat(),
                         "screened_independent_contract_clocks": len(features), "screened_independent_clocks": features.signal_at.nunique()}}


def paired_results(native, wide, side, cutoff):
    net = f"{side.lower()}_net_pct"
    signed = 1 if side == "LONG" else -1
    (base, variant) = [arm.set_index("signal_at")[["timestamp", "complete_at", "block_start", "contract", "price_sign", net]].sort_index()
                       for arm in (native, wide)]
    matched = variant.join(base, how="left", rsuffix="_native", validate="one_to_one")
    if not matched[["timestamp", "complete_at"]].equals(matched[["timestamp_native", "complete_at_native"]].set_axis(["timestamp", "complete_at"], axis=1)):
        raise ValueError("Pair both candidates at identical fill and exit times")
    priced = matched.dropna(subset=[net, f"{net}_native", "price_sign", "price_sign_native"])
    paid, omitted, stable = stable_paid(priced, net)
    delta = priced[net] - priced[f"{net}_native"]
    wins_added = priced[net].gt(0.).astype(int) - priced[f"{net}_native"].gt(0.).astype(int)
    matched_omissions = {month.isoformat(): {"net_delta_pct_points": float(delta.loc[priced.block_start.ne(month)].sum()),
                            "losses_avoided": int(wins_added.loc[priced.block_start.ne(month)].sum()),
                            "funded": omitted[month.isoformat()]}
                         for month in sorted(priced.block_start.unique())}
    best_trade = priced[net].idxmax() if len(priced) else None
    best_contract = priced.groupby("contract")[net].sum().idxmax() if len(priced) else None
    without_best = observed_target(priced.loc[priced.index != best_trade, net])
    return {"floor": cutoff, "offered": len(matched), "priced_pairs": len(priced), "changed_contract": int(priced.contract.ne(priced.contract_native).sum()),
            "new_price_direction_hits": int(priced.price_sign.eq(signed).sum()), "old_price_direction_hits": int(priced.price_sign_native.eq(signed).sum()),
            "funded": paid, "native_funded": observed_target(priced[f"{net}_native"]), "net_delta_pct_points": float(delta.sum()),
            "funded_without_best_trade": without_best,
            "funded_without_best_contract": observed_target(priced.loc[priced.contract.ne(best_contract), net]),
            "losses_avoided": int(wins_added.sum()), "omit_each_month": matched_omissions,
            "passes": bool(len(priced) == len(matched) and stable and without_best["meets_55_and_positive_net_in_this_sample"] and all(
                row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in matched_omissions.values()))}


def settle(report, book, identities, clocks):
    choices = {side: {key: REF.PARSE(pd.DataFrame(rows, columns=FIELDS)) for key, rows in pairs.items()}
               for side, pairs in report["plan"].items()}
    known = [*book["new_exact_receipts"], *identities["new_exact_receipts"]]
    symbols = {row["coin"]: symbol for symbol, row in json.loads(REF.CATALOG.read_bytes()).items()}
    marks = pd.MultiIndex.from_frame(clocks[[*REF.CLOCK, "cohort"]])
    requested = {}
    for side, pairs in choices.items():
        wide = pairs["wide"]
        for rows in pairs.values():
            if (not rows.signal_at.is_unique or not rows.verdict.eq(side).all() or not rows.ticker.map(symbols).eq(rows.contract).all()
                    or not pd.MultiIndex.from_frame(rows[[*REF.CLOCK, "cohort"]]).isin(marks).all()):
                raise ValueError("Each plan must retain a unique physical USD-M forecast per side and reserved clock")
        direction = np.where(wide.price_up_probability.ge(wide.price_down_probability), "LONG", "SHORT")
        if not wide.verdict.eq(direction).all() or not wide.probability.between(0., 1.).all():
            raise ValueError("The score must support the direction of the predicted price movement")
        monthly = wide.sort_values(["probability", "signal_at"], ascending=[False, True]).groupby("block_start").head(DIAGNOSTIC_PER_MONTH)
        mask = wide.signal_at.isin(monthly.signal_at) | wide.probability.ge(min(FLOORS)) | wide.cohort.eq(REF.STRICT)
        chosen = wide.loc[mask]
        requested[f"{side}/wide"] = chosen
        requested[f"{side}/native"] = pairs["native"].loc[pairs["native"].signal_at.isin(chosen.signal_at)]
    if report["status"] == "settled":
        new, coverage = report["new_exact_receipts"], report["funding_coverage"]
        paid = depth.leaders.receipt_rows([*known, *new])
        required = pd.concat(requested.values()).drop_duplicates(REF.KEYS)
        if (not pd.MultiIndex.from_frame(required[REF.KEYS]).isin(pd.MultiIndex.from_frame(paid[REF.KEYS])).all()
                or len(required) != coverage["required_contract_clocks"] or coverage["missing_exact"]):
            raise ValueError("The settled receipt archive must cover every contract in the frozen comparison")
    else:
        paid, coverage, new = depth.price_plans(report, requested, known, all_choices=True, cache=RECEIPTS)
    groups = {}
    for cohort in clocks.cohort.unique():
        groups[cohort] = {}
        for side, pairs in choices.items():
            wide, native = [pairs[key].loc[pairs[key].cohort.eq(cohort)].merge(paid, on=REF.KEYS, how="left", validate="one_to_one")
                            for key in ("wide", "native")]
            diagnostic = wide.loc[wide.signal_at.isin(requested[f"{side}/wide"].signal_at)]
            groups[cohort][side] = {
                state: {"nomination_clocks": len(scope), "highest_score": float(scope.probability.max()) if len(scope) else None,
                        "at_55": paired_results(native, scope.loc[scope.probability.ge(TARGET)], side, TARGET),
                        "diagnostic": paired_results(native, diagnostic.loc[diagnostic.signal_at.isin(scope.signal_at)], side, None),
                        "earlier_rule": paired_results(native, scope.loc[scope.probability.ge(cut)], side, cut) if cut else None}
                for state in ("all", *STATES)
                for scope in [wide if state == "all" else wide.loc[wide.market_regime.eq(state)]]
                for cut in [report["earlier_rules"][side].get(state)]}
            print(cohort, side, {name: groups[cohort][side]["all"][name]["funded"] for name in ("at_55", "diagnostic")}, flush=True)
    return {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "settled", "funding_coverage": coverage,
            "new_exact_receipts": new, "by_calendar": groups}


def main():
    sources = {"reference_quotes_sha256": REF.OUT, "frozen_leaders_sha256": depth.leaders.OUT}
    blobs = {key: path.read_bytes() for key, path in sources.items()}
    hashes = {key: sha256(blob).hexdigest() for key, blob in blobs.items()}
    book, identities = map(json.loads, blobs.values())
    if (any(row["status"] != "settled" for row in (book, identities))
            or any(book[key] != identities[key] for key in ("revision", "expanded_revision", *REF.COST))
            or identities["sources"]["reference_quotes_sha256"] != hashes["reference_quotes_sha256"]):
        raise ValueError("Use registered exact prices and native leaders for the same execution geometry")
    _, baseline, registered = REF.registered_models()
    clocks, original = REF.verified_plan(book, registered, baseline)
    native = depth.leaders.verified_plan(identities, original, identities["sources"])
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        observed = kst_now()
        states = STUDY.PAYOFF.funded.market_history(observed, start=START)
        plan = prepare(clocks, original, states, book, native)
        report = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)}, **plan,
                  "status": "sealed_before_pricing", "sources": hashes, "observed_at_kst": observed.isoformat(),
                  "scope": "Fit price sign and the conditional cost hurdle on the full liquid 2024 hourly panel. Set any regime floor on 2025 "
                           "hourly proxy nominations before scoring 2026. Rank the full liquid USD-M pool by joint probability of moving in "
                           "the forecast direction and paying costs. Compare with the old nomination for that side at the same 4h clock, using minute "
                           "quotes and funding. Reserved clocks are separate from training, but other experiments may have used them. Proxy results "
                           "omit funding and enter at the hour, so only the separate minute receipts measure the actual cost model."}
        write_json(OUT, report)
    if report["sources"] != hashes or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("Use the original sealed nominations and price sources")
    if report["status"] != "settled" or "concentration_audited" not in report:
        write_json(OUT, {**settle(report, book, identities, clocks), "concentration_audited": True})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
