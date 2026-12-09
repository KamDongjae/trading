"""Run fixed chronological comparisons of directional score bias windows."""
import argparse
import json
from pathlib import Path
import pandas as pd

from monitor_score_replacements import (
    BLOCK, EXCHANGES, MIN_BAND_COUNT, QUOTE_LAG, ROOT, direction_report, load_data,
)
from score_peer_context import attach_peer_context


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
    parser.add_argument("--exchange", choices=EXCHANGES)
    parser.add_argument("--output", type=Path, default=ROOT / "results/score_direction_bias_walkforward.json")
    parser.add_argument("--strength", action="store_true", help="Compare slope adjustment against the 8-hour baseline")
    parser.add_argument("--robust", action="store_true", help="Compare median and time-weighted 8-hour correction")
    parser.add_argument("--decisions", action="store_true", help="Compare the higher-score direction against current scores")
    parser.add_argument("--classifier", action="store_true", help="Also compare a classifier trained on return direction")
    parser.add_argument("--score-context", action="store_true", help="Also learn from the current long and short scores")
    parser.add_argument("--market-context", action="store_true", help="Also learn from market-wide indicator medians")
    parser.add_argument("--regime-bias", action="store_true", help="Compare bias estimated from similar market momentum")
    parser.add_argument("--tree-direction", action="store_true", help="Compare a nonlinear direction forecast")
    parser.add_argument("--error-direction", action="store_true", help="Learn where the existing direction is wrong")
    parser.add_argument("--price-path", action="store_true", help="Also use trailing 1, 4 and 24-hour price returns")
    parser.add_argument("--trend-agreement", action="store_true", help="Compare soft weighting in market-aligned incumbent cases")
    parser.add_argument("--recent-training", action="store_true", help="Compare a model fitted to the latest seven training days")
    parser.add_argument("--probability-score", action="store_true", help="Compare scores based on directional probabilities")
    parser.add_argument("--relative-context", action="store_true", help="Also test percentile features within a market snapshot")
    parser.add_argument("--consensus", action="store_true", help="Test an ensemble weighted by already realized direction accuracy")
    parser.add_argument("--disagreement-model", action="store_true", help="Fit on earlier conflicting direction choices")
    parser.add_argument("--peer-context", action="store_true", help="Compare earlier same-symbol returns across exchanges")
    parser.add_argument("--market-relative", action="store_true", help="Compare separately fitted market and relative coin returns")
    parser.add_argument("--side-value", action="store_true", help="Calibrate indicated long and short strength on a common payoff scale")
    parser.add_argument("--ticker-residual", action="store_true", help="Adapt to already settled coin-specific residuals")
    parser.add_argument("--seasonal-context", action="store_true", help="Test historical intraday and weekend patterns")
    parser.add_argument("--multihorizon", action="store_true", help="Combine one-, two-, and four-hour forecasts")
    args = parser.parse_args()
    windows = (8, 48)
    reports = {}
    peer_samples = {}
    if args.peer_context:
        peer_samples = {exchange: load_data(args.as_of, exchange, include_pending=True, include_past_returns=True)
                        for exchange in EXCHANGES}
    for exchange in (args.exchange,) if args.exchange else EXCHANGES:
        price_path = args.price_path or args.peer_context or args.market_relative or (args.consensus and exchange != "binance")
        if args.peer_context:
            data = attach_peer_context(peer_samples[exchange], {
                name: samples for name, samples in peer_samples.items() if name != exchange
            })
        else:
            data = load_data(args.as_of, exchange, include_pending=True, include_past_returns=price_path)
        watermark = data.timestamp.max()
        periods = []
        for start in pd.date_range(args.start, watermark - BLOCK - QUOTE_LAG, freq=BLOCK):
            end = start + BLOCK
            sample = data[data.timestamp.lt(end)]
            if any((args.decisions, args.classifier, args.score_context, args.market_context,
                    args.regime_bias, args.tree_direction, args.error_direction, args.price_path,
                    args.trend_agreement, args.recent_training, args.probability_score,
                    args.relative_context, args.consensus, args.disagreement_model, args.peer_context,
                    args.market_relative, args.side_value, args.ticker_residual, args.seasonal_context,
                    args.multihorizon)):
                summary = direction_report(sample, start, (8,), classify=args.classifier,
                                           score_context=args.score_context, market_context=args.market_context,
                                           regime_bias=args.regime_bias or (args.consensus and exchange != "binance"),
                                           tree_direction=args.tree_direction or (args.consensus and exchange == "bithumb"),
                                           error_direction=args.error_direction or args.price_path,
                                           price_path=price_path and (args.price_path or args.peer_context or args.consensus),
                                           trend_agreement=args.trend_agreement or (args.consensus and exchange == "binance"),
                                           recent_training=args.recent_training,
                                           probability_score=args.probability_score,
                                           relative_context=args.relative_context, consensus=args.consensus,
                                           disagreement_model=args.disagreement_model, peer_context=args.peer_context,
                                           market_relative=args.market_relative, side_value=args.side_value,
                                           ticker_residual=args.ticker_residual,
                                           seasonal_context=args.seasonal_context, multihorizon=args.multihorizon)
                adaptive = summary.get("recent_bias_8h")
                if adaptive is None:
                    continue
                decisions = adaptive["direction_choice_comparison"]
                outcomes = {"recent_bias_8h": decisions}
                for name in ("direction_classifier", "direction_classifier_8h",
                             "score_context", "score_context_8h", "market_context", "market_context_8h",
                             "regime_bias_24h", "regime_bias_48h", "direction_tree", "direction_tree_8h",
                             "incumbent_error_tree", "incumbent_error_price_path",
                             "trend_agreement_25", "trend_agreement_50", "recent_training_7d",
                             "direction_tree_probability", "incumbent_error_probability",
                             "incumbent_error_relative_context", "adaptive_consensus",
                             "disagreement_return", "disagreement_probability",
                             "disagreement_return_blend", "disagreement_probability_blend",
                             "incumbent_error_peer_context", "market_relative", "market_relative_8h", "side_value",
                             "ticker_residual_48h", "ticker_residual_96h", "seasonal_context", "seasonal_context_8h",
                             "multihorizon", "multihorizon_8h", "multihorizon_blend"):
                    if name in summary:
                        outcomes[name] = summary[name]["direction_choice_comparison"]
                parity = {name: summarize_pairs(adaptive, summary[name])
                          for name in outcomes if name != "recent_bias_8h"}
                periods.append({"start_kst": str(start), "end_kst_exclusive": str(end),
                                "decisions": outcomes, "parity_vs_8h": parity,
                                "disagreement_vs_8h": {
                                    name: summary[name]["disagreement_vs_8h"] for name in outcomes
                                    if "disagreement_vs_8h" in summary[name]
                                },
                                "disagreement_vs_price_path": summary.get(
                                    "incumbent_error_peer_context", {}
                                ).get("disagreement_vs_price_path")})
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
