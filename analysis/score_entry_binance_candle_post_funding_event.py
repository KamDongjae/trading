"""Nominate new four-hour USD-M positions after a funding surprise and a closed price reaction."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_joint_candidate_depth_replay as depth
import score_entry_binance_candle_funding as funding
from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, CROSS, SEVERITY, ARCHIVE = depth.REF, depth.STUDY, depth.CROSS, depth.SEVERITY, depth.ARCHIVE
DENSE, HOLDOUT, ROTATION = CROSS.dense, REF.TOP.balanced, STUDY.ROTATION
OUT = depth.OUT.with_stem("score_entry_binance_candle_post_funding_event")
RECEIPTS = OUT.parent / ".cache/binance_post_funding_event_receipts.json"
SINCE = pd.Timestamp("2025-10-19")
MIDYEAR = pd.Timestamp("2026-07-01")
EVENT_FIELDS = ("surprise_bps", "relative_hour", "volatility", "taker_imbalance", "log_turnover")
SCORES = ("prefill_price_up", "prefill_price_down", "signed_strength", "long_score", "short_score", "verdict", "probability")
PLAN_FIELDS = (*REF.CLOCK, "cohort", "contract", "ticker", "paid_at", "funding_rate", *EVENT_FIELDS, *SCORES)
ARMS = ("model", "price_continuation", "funding_unwind")


def event_points(tape):
    stamps = tape.index
    hours = stamps.round("h")
    gaps = stamps.to_series().diff().dt.total_seconds() / 3600.
    normalized = (tape * 80_000. / gaps).where(gaps.between(.5, 12.))
    expected = normalized.shift().rolling(6, min_periods=5).median()
    points = pd.DataFrame({"paid_at": stamps, "funding_rate": tape.to_numpy(), "surprise_bps": (normalized - expected).to_numpy()},
                          index=hours + DENSE.HOUR).rename_axis("signal_at")
    points = points.loc[(abs(stamps - hours) <= pd.Timedelta(minutes=1)) & ~points.index.duplicated(keep=False)]
    return points.loc[points.surprise_bps.abs().ge(8.)]


def scan_events(path, contract, ticker, bitcoin, market):
    points = event_points(funding.local_rates(ticker)).loc[SINCE:]
    filename = path / f"binance_{ticker}_1h.csv"
    if points.empty or not filename.is_file():
        return None
    bars = DENSE.market.bars(filename).loc[SINCE - pd.Timedelta(days=4):]
    observed = DENSE.asset_features(bars).shift(freq=DENSE.HOUR)
    rows = points.join(observed).join(bitcoin).join(market)
    rows = rows.assign(relative_hour=rows.r1 - rows.btc_r1, volatility=rows.sd24.clip(lower=.25),
                       taker_imbalance=rows.flow4, priority=rows.surprise_bps.abs() * np.log1p(rows.typical / 500_000.))
    eligible = (rows.typical.ge(500_000.) & rows.market_regime.isin(HOLDOUT.STATES)
                & rows.relative_hour.abs().ge(.35 * rows.volatility) & rows[list(EVENT_FIELDS)].notna().all(axis=1))
    rows = rows.loc[eligible].copy()
    prices = bars.close.shift(-3).div(bars.open).where(bars.close.rolling(4).count().shift(-3).eq(4))
    rows["proxy_ratio"] = prices.reindex(rows.index[rows.index < REF.START])
    return rows.assign(contract=contract, ticker=ticker).reset_index()


def candidates(observed, *, all_nominees=False):
    path = REF.CATALOG.parent
    catalog = json.loads(REF.CATALOG.read_text(encoding="utf-8-sig"))
    kinds = json.loads((path / "_subtypes.json").read_text(encoding="utf-8-sig"))
    members = [(symbol, row["coin"]) for symbol, row in sorted(catalog.items()) if symbol.endswith("USDT") and symbol != "BTCUSDT"
               and (kinds.get(row["coin"]) or ["COIN"])[-1] == "COIN"]
    bitcoin = DENSE.asset_features(DENSE.market.bars(path / "binance_BTC_1h.csv"))[["r1"]].shift(freq=DENSE.HOUR).add_prefix("btc_")
    market = DENSE.funded.market_history(observed, start=SINCE).market_state.rename("market_regime")
    print("Scanning closed funding events across", len(members), "USD-M contracts", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda pair: scan_events(path, *pair, bitcoin, market), members))
    offers = pd.concat([part for part in parts if part is not None and not part.empty], ignore_index=True)
    ranked = offers.sort_values(["signal_at", "priority", "contract"], ascending=[True, False, True])
    if not all_nominees:
        ranked = ranked.drop_duplicates("signal_at")
    return ranked.assign(timestamp=ranked.signal_at + ROTATION.ENTRY, complete_at=ranked.signal_at + ROTATION.ENTRY + ROTATION.HOLD,
                         block_start=ranked.signal_at.dt.to_period("M").dt.start_time).reset_index(drop=True)


def design(rows):
    amount = np.tanh(rows.surprise_bps / 25.)
    reaction = np.tanh(rows.relative_hour / rows.volatility)
    flow = np.tanh(rows.taker_imbalance / .20)
    return np.column_stack([amount, np.abs(amount), reaction, np.abs(reaction), flow, amount * reaction,
                            np.tanh(rows.log_turnover), np.tanh(np.log(rows.volatility)),
                            *(rows.market_regime.eq(state) for state in HOLDOUT.STATES)])


def score(training, held):
    matrix, offers = design(training), design(held)
    prices = training.proxy_ratio
    direction = prices.gt(1.)
    movable = prices.sub(1.).abs().gt(1.e-8)

    def probabilities(features, target):
        if min(target.sum(), len(target) - target.sum()) < MIN_CALIBRATION:
            return np.full(len(offers), (target.sum() + .5) / (len(target) + 1.))
        return LogisticRegression(C=.15, max_iter=200).fit(features, target).predict_proba(offers)[:, 1]

    up = probabilities(matrix[movable], direction.loc[movable]) * (movable.sum() + 1.) / (len(prices) + 2.)
    down = (movable.sum() + 1.) / (len(prices) + 2.) - up
    heads = {}
    for side, aligned in (("LONG", direction & movable), ("SHORT", ~direction & movable)):
        _, paid = entry_returns(pd.Series(side, index=prices.index), 1., prices)
        heads[side] = probabilities(matrix[aligned], paid.loc[aligned].gt(0.))
    p_long, p_short = up * heads["LONG"], down * heads["SHORT"]
    long = up >= down
    return held.assign(prefill_price_up=up, prefill_price_down=down, signed_strength=up-down, long_score=p_long, short_score=p_short,
                       verdict=np.where(long, "LONG", "SHORT"), probability=np.where(long, p_long, p_short))


def valid_plan(report, used):
    plan = report["plan"]
    rows = REF.PARSE(pd.DataFrame(plan["candidates"]))
    long = rows.verdict.eq("LONG")
    if (STUDY.proof_hash(plan) != report["seal_sha256"] or plan["excluded_windows_sha256"] != STUDY.proof_hash(depth.holdout.time_windows(used))
            or not rows.signal_at.is_unique or rows.timestamp.shift(-1).lt(rows.complete_at).any()
            or len(HOLDOUT.without_overlap(rows, used)) != len(rows) or not pd.to_datetime(rows.paid_at, format="ISO8601").lt(rows.signal_at).all()
            or not rows.timestamp.eq(rows.signal_at + ROTATION.ENTRY).all() or not rows.complete_at.eq(rows.timestamp + ROTATION.HOLD).all()
            or not long.eq(rows.signed_strength.ge(0.)).all() or not rows.probability.eq(rows.long_score.where(long, rows.short_score)).all()
            or not rows.probability.le(rows.prefill_price_up.where(long, rows.prefill_price_down)).all()
            or not plan["latest_training_exit_kst"] < REF.START.isoformat()):
        raise ValueError("Use only the independently spaced post-funding candidates and scores sealed before exact pricing")
    return rows


def earlier_proxies(offers):
    training = offers.loc[(offers.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START) & offers.proxy_ratio.gt(0.)]
    training = STUDY.AUDIT.BOOK(training.assign(probability=1.))
    if len(training) < MIN_CALIBRATION or training.proxy_ratio.gt(1.).nunique() != 2:
        raise ValueError("Earlier nonoverlapping proxy trades must include both observed price directions")
    return training


def freeze(used, terms, sources):
    observed = kst_now()
    offers = candidates(observed)
    training = earlier_proxies(offers)
    test = offers.loc[offers.signal_at.ge(REF.START) & (offers.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    chosen, coverage = [], {}
    for name, rows in (("2026_first_half", test.loc[test.signal_at.lt(MIDYEAR)]), ("2026_second_half", test.loc[test.signal_at.ge(MIDYEAR)])):
        other = pd.concat([used, *(frame[REF.WINDOW] for frame in chosen)], ignore_index=True)
        clocks, coverage[name] = HOLDOUT.sample_clocks(rows, other, per_state=24, salt=f"post-funding/{name}")
        chosen.append(rows.loc[rows.signal_at.isin(clocks)].assign(cohort=name))
    held = pd.concat(chosen).sort_values("signal_at")
    if held.cohort.nunique() != 2 or not held.proxy_ratio.isna().all():
        raise ValueError("Reserve two later calendars without price labels before scoring them")
    with threadpool_limits(limits=2):
        forecast = score(training, held)
    forecast["paid_at"] = forecast.paid_at.map(pd.Timestamp.isoformat)
    plan = {"latest_training_exit_kst": training.complete_at.max().isoformat(), "training_proxy_clocks": len(training),
            "excluded_windows_sha256": STUDY.proof_hash(depth.holdout.time_windows(used)), "coverage": coverage,
            "candidates": CROSS.RECORD(forecast, list(PLAN_FIELDS))}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": sources,
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    write_json(OUT, report)
    return report


def arm(rows, name):
    long = {"model": rows.verdict.eq("LONG"), "price_continuation": rows.relative_hour.gt(0.),
            "funding_unwind": rows.surprise_bps.lt(0.)}[name]
    return rows.assign(verdict=np.where(long, "LONG", "SHORT"), probability=rows.long_score.where(long, rows.short_score),
                       net_pct=rows.long_net_pct.where(long, rows.short_net_pct), direction_hit=rows.price_sign.eq(np.where(long, 1, -1)))


def measure(rows):
    return {"price_hits": int(rows.direction_hit.sum()), "funded": observed_target(rows.net_pct)}


def robust_model(rows):
    without_best = rows.drop(rows.net_pct.idxmax()) if len(rows) else rows
    months = {month.isoformat(): measure(rows.loc[rows.block_start.ne(month)]) for month in sorted(rows.block_start.unique())}
    return {**measure(rows), "without_best_trade": measure(without_best), "omit_each_month": months}


def assess(paid):
    reports = {}
    for cohort, rows in paid.groupby("cohort"):
        arms = {name: arm(rows, name) for name in ARMS}
        trial = arms["model"]
        reports[cohort] = {"by_arm": {name: measure(book) for name, book in arms.items()},
                           "by_regime": {state: {name: measure(book.loc[book.market_regime.eq(state)]) for name, book in arms.items()}
                                         for state in HOLDOUT.STATES}, "at_cut": {}}
        for cut in (.45, .50, TARGET):
            eligible = SEVERITY.entries(trial, cut)
            compared = {}
            for name, control in arms.items():
                if name == "model":
                    continue
                left, right = SEVERITY.matched_entries(control, trial, strata=SEVERITY.GROUPS, fixed_cut=cut, trial_cut=cut)
                compared[name] = SEVERITY.robust_comparison(left, right)
            reports[cohort]["at_cut"][f"{cut:.2f}"] = {"model": robust_model(eligible), "matched": compared,
                    "by_regime_and_side": {f"{state}/{side}": robust_model(group)
                                           for (state, side), group in eligible.groupby(["market_regime", "verdict"])}}
    trial = arm(paid, "model").assign(cohort="post_funding")
    base = arm(paid, "price_continuation").assign(cohort="post_funding")
    adaptive = ARCHIVE.observe({"post_funding_model": SEVERITY.admission_frames(base, trial)}, "post_funding", cross_calendar=False)
    return reports, adaptive


def run():
    older, terms, hashes = SEVERITY.source_rows()
    if (terms["fee_per_side"], terms["slippage_per_side"]) != (FEE, SLIP):
        raise ValueError("The developmental proxies must use the original fee and slippage assumptions")
    material = depth.OUT.read_bytes()
    prior = json.loads(material)
    if prior["status"] != "historical_validation" or STUDY.proof_hash(prior["plan"]) != prior["seal_sha256"]:
        raise ValueError("Use the fully priced original candidate-depth calendar to exclude previously tested clocks")
    used = pd.concat([older.loc[older.signal_at.ge(REF.START), REF.WINDOW], REF.PARSE(pd.DataFrame(prior["plan"]["clocks"]))[REF.WINDOW]]).drop_duplicates()
    sources = {**hashes, "candidate_depth_sha256": sha256(material).hexdigest()}
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(used, terms, sources)
    if report["sources"] != sources or any(report[key] != value for key, value in terms.items()):
        raise ValueError("Do not change the original unseen calendar or the execution costs after sealing")
    choices = valid_plan(report, used)
    exact, coverage, new = CROSS.depth.price_plans(report, {"funding_events": choices}, report.get("new_exact_receipts", []), all_choices=True, cache=RECEIPTS)
    quotes = choices.merge(exact, on=REF.KEYS, how="left", validate="one_to_one")
    paid = quotes.dropna(subset=["price_sign", "long_net_pct", "short_net_pct"])
    scores, adaptive = assess(paid)
    evidence = {"independent": scores, "adaptive_six_hours": adaptive}
    write_json(OUT, {**report, "status": "historical_validation" if not coverage["missing_exact"] else "incomplete_pricing",
              "funding_coverage": coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *new],
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": "Nominate contracts with an already paid funding surprise and a "
              "subsequent fully closed hour that moves relative to BTC. Fit price direction and conditional cost clearance on calendar-ordered 2025 "
              "hourly proxies. Lock the new 2026 nominees before using actual five-minute entries, four-hour exits and actual funding."})
    print("Exact post-funding entries", len(paid), "of", len(choices), "prior proxy fit", report["plan"]["training_proxy_clocks"], flush=True)
    print({cohort: {name: (entry["price_hits"], entry["funded"]["wins"], entry["funded"]["n"]) for name, entry in test["by_arm"].items()}
           for cohort, test in scores.items()}, "six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
