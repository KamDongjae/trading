"""Replay the frozen hourly score on actual logged Binance verdict edges."""
import argparse
from io import BytesIO
import json

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_hourly_shadow as hourly
import score_entry_signal_model_audit as signal_model
from score_entry_directional_model_audit import CONTEXT, same_count
from score_entry_net_policy_audit import EXCHANGES, ROOT, TARGET, kst_now, observed_target, score_win_order
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_relative_cut_audit import nonoverlapping_entries
import sys  # noqa: E402
sys.path.append(str(ROOT))  # [2026-12-30] data_paths: C:+D:\trading_data 둘 다 찾기
from data_paths import big_glob, big_path  # noqa: E402
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_binance_hourly_collector_replay.json"
EVENT = ["timestamp", "ticker", "verdict"]


def diagnostics_until(observed):
    chunks = []
    for path in big_glob("binance_score_diagnostics_v2_*.csv", ROOT):
        # Read a fixed prefix and drop any final line the collector has not completed.
        complete, _, _ = path.read_bytes().rpartition(b"\n")
        frame = pd.read_csv(BytesIO(complete), usecols=hourly.DIAGNOSTIC_FIELDS, low_memory=False)
        chunks.append(frame.loc[frame.verdict.isin(("LONG", "SHORT"))])
    if not chunks:
        return pd.DataFrame(columns=hourly.DIAGNOSTIC_FIELDS)
    rows = hourly.normalize_diagnostics(pd.concat(chunks, ignore_index=True))
    return rows.loc[rows.timestamp.le(observed)]


def read_inputs(now):
    market = read_market("binance", now)
    decoded = diagnostics_until(now)
    metadata = json.loads((ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8"))
    symbols = {entry["coin"]: symbol for symbol, entry in metadata.items()}
    with threadpool_limits(limits=4):
        canonical = [signal_model.prepare(venue, now, market=market if venue == "binance" else None) for venue in EXCHANGES]
        _, _, ledger = signal_model.evaluate(pd.concat(canonical, ignore_index=True), START, now)
    rows = ledger.loc[ledger.venue.eq("binance")].reset_index(drop=True)
    base, _ = choose_scores(rows, now)
    eligible = pd.MultiIndex.from_frame(market[EVENT]).isin(pd.MultiIndex.from_frame(base[EVENT]))
    assert int(eligible.sum()) == len(base)
    return market, eligible, decoded, symbols, base


def compare(base, replayed, now):
    alternative = replayed.reindex(columns=EVENT + ["probability", "market_regime"]).rename(
        columns={"probability": "hourly_probability", "market_regime": "hourly_regime"},
    )
    rows = base.merge(alternative, on=EVENT, how="left", validate="one_to_one")
    paired = rows.loc[rows.hourly_probability.notna()].copy()
    assert paired.hourly_regime.eq(paired.market_regime).all()
    sets = {"all_paired": paired, "existing_fixed_55": paired.loc[paired.probability.ge(TARGET)],
            "existing_fixed_55_with_expected_profit": paired.loc[paired.probability.ge(TARGET) & paired.expected_net.gt(0)],
            "existing_adaptive": paired.loc[paired.current_adaptive],
            "hourly_fixed_55": paired.loc[paired.hourly_probability.ge(TARGET)]}
    output = {}
    for name, selected in sets.items():
        if paired.empty:
            continue
        ranking = "hourly_probability" if name == "hourly_fixed_55" else "probability"
        spaced = nonoverlapping_entries(selected.assign(probability=selected[ranking]))
        output[name] = {**policy_report(paired, selected, now),
                        "existing_model_rank_at_same_count": same_count(paired.assign(reference=paired.probability), selected),
                        "nonoverlapping_4h": observed_target(spaced.logged_net),
                        "by_direction_and_regime": {
                            f"{direction}/{regime}": observed_target(group.logged_net)
                            for (direction, regime), group in selected.groupby(["verdict", "market_regime"])
                        }}
    alignment = paired.rename(columns={"logged_net": "net_pct"})
    return {"settled_canonical_signals": len(base), "paired_signals": len(paired),
            "paired_by_month": paired.timestamp.dt.strftime("%Y-%m").value_counts().to_dict(),
            "unmatched_by_month": rows.loc[rows.hourly_probability.isna(), "timestamp"].dt.strftime("%Y-%m").value_counts().to_dict(),
            "rank_alignment": {col: score_win_order(alignment, col, CONTEXT) for col in ("probability", "hourly_probability")},
            "policies": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    bundle = joblib.load(hourly.BUNDLE)
    market, eligible, diagnoses, symbols, base = read_inputs(now)
    if not bundle["latest_calibration_outcome"] < base.timestamp.min():
        raise ValueError("Archive calibration overlaps the collector evaluation period")
    available = pd.MultiIndex.from_frame(base[EVENT]).isin(pd.MultiIndex.from_frame(diagnoses[EVENT]))
    print("Canonical signals", len(base), "same-time V3 diagnostics", int(available.sum()), flush=True)
    replayed, status = hourly.prepare(market, eligible, diagnoses, bundle, symbols)
    result = compare(base, replayed, now)
    write_json(OUTPUT, {
        "stage": "historical_collector_replay", "observed_at_kst": now.isoformat(), "archive_trial_revision": bundle["revision"],
        "input_checks": status, "matched_diagnostic_signals": int(available.sum()),
        "protocol": "Score actual historical Binance verdict edges with the frozen archive transfer model and exactly the same closed-hour feature checks as the prospective trial. Use only diagnostics with the same timestamp, ticker and side; market inputs reflect the recorded live regime. Keep the original next-quote entry, four-hour net outcome and costs. The original comparison is a separate chronological pooled-and-local model fitted only on outcomes settled before its scored block. Equal-count ranking is a retrospective comparison within block, state and side. No historical score was published as a forward observation or inserted into a live journal.",
        **result,
    })
    print("Paired", result["paired_signals"], status, result["rank_alignment"], flush=True)
    for name, item in result["policies"].items():
        print(name, item["all"], item["existing_model_rank_at_same_count"], flush=True)


if __name__ == "__main__":
    main()
