"""Replay earlier server score-crossing signals with quote-matched 4h outcomes."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from score_entry_archive_audit import CONTEXT, EARLY, SIGNAL_WINDOW
from score_entry_context import five_regimes
from score_entry_directional_model_audit import same_count
from score_entry_net_policy_audit import BLOCK, HORIZON, QUOTE_TOLERANCE, ROOT, STATES, TARGET, kst_now, performance
from score_entry_net_policy_audit import score_win_order
from score_entry_opportunity_audit import fit_classifier
from score_entry_policy_stability_audit import choose_scores, policy_report
from score_entry_signals import match_entry_quotes, read_market
from simulation_review import write_json

SOURCE = ROOT / "claude_view/signal_outcomes.csv"
OUT = ROOT / "results/score_entry_score_trigger_audit.json"
COMPONENTS = ("ema", "pp", "cvd", "oi", "volz", "m30", "liq")
VENUES = ("bithumb", "upbit")
FEATURES = ("score", *COMPONENTS, "is_short", "is_upbit", *(f"state_{name}" for name in STATES))


def read_trigger_log():
    columns = ["signal_id", "opened_ts", "exchange", "ticker", "direction", "entry_price", "score", "regime", *COMPONENTS]
    log = pd.read_csv(SOURCE, usecols=columns).rename(columns={"opened_ts": "timestamp"})
    log.timestamp = pd.to_datetime(log.timestamp)
    for column in ["entry_price", "score", *COMPONENTS]:
        log[column] = pd.to_numeric(log[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return log


def prepare(log, venue, market, now):
    raw = log.loc[log.exchange.eq(venue) & log.timestamp.le(now - SIGNAL_WINDOW)
                  & log.entry_price.gt(0) & log.direction.isin(("long", "short"))
                  & log.score.between(0, 100)].drop_duplicates("signal_id").sort_values("timestamp")
    prior = raw.groupby(["ticker", "direction"], sort=False).timestamp.diff()
    candidates = raw.loc[prior.isna() | prior.ge(pd.Timedelta(hours=6))]
    events = candidates.loc[candidates.timestamp.ge(market.timestamp.min())].copy()
    tape_state = market[["timestamp", "ticker"]].assign(known_state=five_regimes(market))
    events = pd.merge_asof(events, tape_state, on="timestamp", by="ticker", direction="backward",
                           tolerance=pd.Timedelta(minutes=15))
    logged_state = events.regime.replace({"상승장": "up", "하락장": "down", "횡보장": "range"})
    events["market_regime"] = logged_state.where(logged_state.isin(STATES[:-1]), events.known_state.fillna("unknown"))
    events["verdict"] = events.direction.str.upper()
    events["long_score"] = events.score.where(events.verdict.eq("LONG"))
    events["short_score"] = events.score.where(events.verdict.eq("SHORT"))
    fills, outcomes = match_entry_quotes(market, events, now)
    rows = outcomes.dropna(subset=["net_pct"]).assign(
        venue=venue, logged_net=lambda x: x.net_pct, complete_at=lambda x: x.target + QUOTE_TOLERANCE,
        incumbent_score=lambda x: x.score, native=lambda x: x.score / 100, is_short=lambda x: x.verdict.eq("SHORT"),
        is_upbit=venue == "upbit", win=lambda x: x.net_pct.gt(0),
    )
    for state in STATES:
        rows[f"state_{state}"] = rows.market_regime.eq(state)
    counts = {
        "valid_journal_signals_before_deduplication": len(raw), "six_hour_cooled_journal": len(candidates),
        "eligible_on_quote_tape": len(events), "known_entry_quote": int(fills.fill_time.notna().sum()),
        "known_4h_outcome": len(rows), "tape_start_kst": market.timestamp.min().isoformat() if len(market) else None,
        "all_matched": performance(rows.logged_net),
    }
    return rows, counts


def forecast(data, now):
    fields = list(FEATURES)
    results, metadata = [], []
    for start in pd.date_range(EARLY, now, freq=BLOCK):
        train = data.loc[data.complete_at.lt(start)]
        batch = data.loc[data.timestamp.between(start, start + BLOCK, inclusive="left")].copy()
        if batch.empty:
            continue
        pooled = fit_classifier(train, fields, "win")
        if pooled is None:
            continue
        assert train.timestamp.lt(start).all()
        batch["model"] = pooled.predict_proba(batch[fields])[:, 1]
        for venue, sample in batch.groupby("venue"):
            own = train.loc[train.venue.eq(venue)]
            local = fit_classifier(own, fields, "win")
            if local is not None:
                weight = len(own) / (len(own) + 48)
                batch.loc[sample.index, "model"] = (
                    (1 - weight) * sample.model + weight * local.predict_proba(sample[fields])[:, 1]
                )
        metadata.append({"start_kst": start.isoformat(), "training_outcomes": len(train),
                         "latest_training_known_kst": train.complete_at.max().isoformat()})
        results.append(batch.assign(block_start=start))
    return (pd.concat(results, ignore_index=True) if results else pd.DataFrame()), metadata


def compare(data, now):
    native, _ = choose_scores(data.assign(probability=data.native), now)
    fitted, decisions = choose_scores(data.assign(probability=data.model), now)
    basis = data.assign(reference=data.native)
    policies = {}
    for name in ("fixed_reference", "current_adaptive", "stable_adaptive_evidence_only"):
        base, picked = native.loc[native[name]], fitted.loc[fitted[name]]
        policies[name] = {
            "native_score": policy_report(native, base, now), "trained_score": policy_report(fitted, picked, now),
            "native_score_rank_same_count": same_count(basis, picked),
        }
    return {
        "scored_signals": len(data),
        "same_signal_rank_alignment": {k: score_win_order(data, k, CONTEXT) for k in ("native", "model")},
        "policies": policies, "trained_cut_history": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    log = read_trigger_log()
    reports, signals = {}, []
    with threadpool_limits(limits=4):
        for venue in VENUES:
            market = read_market(venue, now)
            data, coverage = prepare(log, venue, market, now)
            reports[venue] = {"coverage": coverage}
            signals.append(data)
            print(venue, coverage, flush=True)
        scored, boundaries = forecast(pd.concat(signals, ignore_index=True), now)
    if not scored.empty:
        for venue, rows in scored.groupby("venue"):
            reports[venue]["walkforward"] = compare(rows, now)
    write_json(OUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Server score-threshold crossing journal. This is a different observed signal stream from the collector final verdict. Keep the first trigger in each same ticker/side sequence with a six-hour gap. Use the first later quote within 15 minutes and the 4h exit within seven minutes, at the existing slippage and fees. Only scores and components recorded at the signal and prior available tape regimes are features. Refit on already settled labels in 3-day blocks. Compare candidates and native-score ranking within the same block, state and direction at equal counts.",
        "training": boundaries, "exchanges": reports,
    })
    for venue, result in reports.items():
        for name, row in result.get("walkforward", {}).get("policies", {}).items():
            print(venue, name, row["native_score"]["all"], row["trained_score"]["all"],
                  row["native_score_rank_same_count"], flush=True)


if __name__ == "__main__":
    main()
