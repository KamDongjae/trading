"""Run fixed chronological comparisons of directional score bias windows."""
import argparse
import json
from pathlib import Path
import pandas as pd

from monitor_score_replacements import (
    BLOCK, EXCHANGES, MIN_BAND_COUNT, QUOTE_LAG, ROOT, direction_report, load_data,
)


def summarize_pairs(reference, challenger):
    differences = []
    for band, a in reference["shared_bands"].items():
        b = challenger["shared_bands"].get(band)
        if b and min(a["long_n"], a["short_n"], b["long_n"], b["short_n"]) >= MIN_BAND_COUNT:
            differences.append((abs(a["long_minus_short_net_pp"]), abs(b["long_minus_short_net_pp"])))
    if not differences:
        return {"common_bands": 0}
    before, after = zip(*differences)
    return {
        "common_bands": len(before),
        "reference_gap_pp": sum(before) / len(before),
        "challenger_gap_pp": sum(after) / len(after),
        "bands_improved": sum(b < a for a, b in differences),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--as-of", type=pd.Timestamp, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/score_direction_bias_walkforward.json")
    parser.add_argument("--strength", action="store_true", help="Compare slope adjustment against the 8-hour baseline")
    parser.add_argument("--robust", action="store_true", help="Compare median and time-weighted 8-hour correction")
    parser.add_argument("--decisions", action="store_true", help="Compare the higher-score direction against current scores")
    parser.add_argument("--classifier", action="store_true", help="Also compare a classifier trained on return direction")
    parser.add_argument("--score-context", action="store_true", help="Also learn from the current long and short scores")
    parser.add_argument("--market-context", action="store_true", help="Also learn from market-wide indicator medians")
    args = parser.parse_args()
    windows = (8, 48)
    reports = {}
    for exchange in EXCHANGES:
        data = load_data(args.as_of, exchange, include_pending=True)
        watermark = data.timestamp.max()
        periods = []
        for start in pd.date_range(args.start, watermark - BLOCK - QUOTE_LAG, freq=BLOCK):
            end = start + BLOCK
            sample = data[data.timestamp.lt(end)]
            if args.decisions or args.classifier or args.score_context or args.market_context:
                summary = direction_report(sample, start, (8,), classify=args.classifier,
                                           score_context=args.score_context, market_context=args.market_context)
                adaptive = summary.get("recent_bias_8h")
                if adaptive is None:
                    continue
                decisions = adaptive["direction_choice_comparison"]
                outcomes = {"recent_bias_8h": decisions}
                for name in ("direction_classifier", "direction_classifier_8h",
                             "score_context", "score_context_8h", "market_context", "market_context_8h"):
                    if name in summary:
                        outcomes[name] = summary[name]["direction_choice_comparison"]
                parity = {name: summarize_pairs(adaptive, summary[name])
                          for name in outcomes if name != "recent_bias_8h"}
                periods.append({"start_kst": str(start), "end_kst_exclusive": str(end),
                                "decisions": outcomes, "parity_vs_8h": parity})
                print(exchange, str(start.date()), {
                    label: result["opposite_choices"] for label, result in outcomes.items()
                }, flush=True)
                continue
            alternatives_to_8h = args.strength or args.robust
            methods = ("median", "decay") if args.robust else ()
            summary = direction_report(
                sample, start, (8,) if alternatives_to_8h else windows, args.strength, methods,
            )
            reference = summary.get("recent_bias_8h" if alternatives_to_8h else "recent_bias_challenger")
            if reference is None:
                continue
            if alternatives_to_8h:
                candidates = [f"recent_bias_8h_{method}" for method in methods]
                if args.strength:
                    candidates.append("strength_24h")
                comparisons = {name: summarize_pairs(reference, summary[name]) for name in candidates}
                comparison_key = "comparisons_to_8h"
            else:
                comparisons = {
                    str(hours): summarize_pairs(reference, summary[f"recent_bias_{hours}h"])
                    for hours in windows
                }
                comparison_key = "comparisons_to_24h"
            periods.append({"start_kst": str(start), comparison_key: comparisons,
                            "rows": summary["paired_rows"]})
            print(exchange, str(start.date()), comparisons, flush=True)
        reports[exchange] = periods
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
