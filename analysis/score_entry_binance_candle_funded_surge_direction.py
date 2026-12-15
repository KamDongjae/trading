"""Test a pre-2025 direction model on exact two-sided cashflows at the same surge clocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import score_entry_binance_candle_funded_surge_onset as surge
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, ROTATION = surge.AUDIT, surge.ROTATION
OUT = surge.OUT.with_stem("score_entry_binance_candle_funded_surge_direction")
MOVEMENT_DIAGNOSTICS = (.60, .65, .70)


def features(rows, *, direction):
    movement = (rows.move1 / rows.atr_pct).clip(-4., 4.)
    onset = rows.arm.eq(surge.ARMS[0]).astype(float)
    values = {"onset": onset, "log_atr": np.log(rows.atr_pct).clip(-3., 3.)}
    if direction:
        values.update(excess_last_hour=((rows.move1 - rows.median1) / rows.atr_pct).clip(-4., 4.),
                      relative_four=((rows.r4 - rows.market_r4) / rows.atr_pct).clip(-4., 4.),
                      market_breadth=rows.breadth - .5, strength=rows.strength.clip(0., 8.) / 4.)
    else:
        values.update(asset_move=movement.abs(), market_move=rows.median1.abs().clip(0., 4.),
                      absolute_relative_four=((rows.r4 - rows.market_r4) / rows.atr_pct).abs().clip(0., 4.))
    result = pd.DataFrame(values, index=rows.index)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("A scored surge requires finite pre-entry market and contract features")
    return result


def fit(earlier, *, direction):
    long_wins, short_wins = earlier.proxy_net.gt(0.), earlier.proxy_short_net.gt(0.)
    if (long_wins & short_wins).any():
        raise ValueError("Each hour's contract can only cover price costs on one side")
    moved = long_wins | short_wins
    sample = earlier.loc[moved] if direction else earlier
    labels = long_wins.loc[sample.index] if direction else moved
    design = features(sample, direction=direction)
    result = LogisticRegression(C=.1, max_iter=250).fit(design, labels)
    return result, {"earlier_clocks": len(sample), "positive_labels": int(labels.sum()),
                    "latest_hourly_close_kst": sample.complete_at.max().isoformat(),
                    "intercept": float(result.intercept_[0]),
                    "coefficients": dict(zip(design.columns, result.coef_[0].tolist(), strict=True))}


def preferences(rows, moved, direction):
    p_move = moved.predict_proba(features(rows, direction=False))[:, 1]
    p_long_share = direction.predict_proba(features(rows, direction=True))[:, 1]
    long, short = p_move * p_long_share, p_move * (1. - p_long_share)
    if not np.allclose(long + short, p_move, atol=1e-12, rtol=0.):
        raise ValueError("Both side probabilities must add up to the cost-sized movement probability")
    return rows.assign(p_move=p_move, p_long=long, p_short=short)


def scope_report(rows):
    chosen_long = rows.p_long.ge(rows.p_short)
    adaptive = rows.assign(verdict=np.where(chosen_long, "LONG", "SHORT"),
                           net_pct=rows.net_pct.where(chosen_long, rows.short_net_pct),
                           probability=rows.p_long.where(chosen_long, rows.p_short))
    long_wins, short_wins = rows.net_pct.gt(0.), rows.short_net_pct.gt(0.)
    if (long_wins & short_wins).any() or rows[["net_pct", "short_net_pct"]].isna().any(axis=None):
        raise ValueError("Every comparison needs two verified, mutually exclusive funded outcomes")
    stats = {"always_long": surge.HOLDOUT.costs.robust(rows),
             "always_short": surge.HOLDOUT.costs.robust(rows.assign(net_pct=rows.short_net_pct)),
             "direction_model": surge.HOLDOUT.costs.robust(adaptive),
             "direction_model_at_55": surge.HOLDOUT.costs.robust(adaptive.loc[adaptive.probability.ge(TARGET)]),
             "clock_outcomes": {"both_lose": int((~long_wins & ~short_wins).sum()), "long_only": int(long_wins.sum()),
                                "short_only": int(short_wins.sum()), "selected_long": int(chosen_long.sum())},
             "same_context_score_order": score_win_order(adaptive, "probability", ("arm", "verdict"))}
    stats["opportunity_floors"] = {}
    for cutoff in MOVEMENT_DIAGNOSTICS:
        elected = rows.p_move.ge(cutoff)
        stats["opportunity_floors"][str(cutoff)] = {
            "clocks_where_one_side_won": int(((long_wins | short_wins) & elected).sum()),
            "directional_book": surge.HOLDOUT.costs.robust(adaptive.loc[elected]),
        }
    return stats


def main(args):
    source_bytes = surge.OUT.read_bytes()
    source = json.loads(source_bytes)
    if (AUDIT.FEE, AUDIT.SLIP) != (source["fee_per_side"], source["slippage_per_side"]):
        raise ValueError("The direction comparison cannot change the reconciled transaction costs")
    rows, _ = surge.calendar.calendar(gate_builder=surge.surge_gates, require_trend=False)
    earlier = rows.loc[rows.proxy_net.notna() & rows.proxy_short_net.notna()
                       & (rows.complete_at + AUDIT.SETTLEMENT_LAG).lt(surge.FIRST_TEST)]
    movement, move_fit = fit(earlier, direction=False)
    direction, direction_fit = fit(earlier, direction=True)
    arms = {}
    for name in surge.ARMS:
        clock_ids = pd.DatetimeIndex([pair[name] for pair in source["sampled_pairs_kst"]])
        arm = rows.loc[rows.arm.eq(name)].set_index("signal_at", drop=False).rename_axis("clock_key").loc[clock_ids]
        if not arm.signal_at.ge(surge.FIRST_TEST).all():
            raise ValueError("All verified surge outcomes must remain held out")
        arms[name] = preferences(arm, movement, direction)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    books, pricing = ROTATION.settle(arms, pd.concat(arms.values()).signal_at, observed, cache=args.funding_receipts)
    for name, book in books.items():
        expected = source["all_years"][name]["matched_book"]["result"]["verified"]
        actual = AUDIT.quality(book)["verified"]
        if not np.isclose(actual["sum_net_pct"], expected["sum_net_pct"], rtol=0., atol=1e-10) or actual["n"] != expected["n"]:
            raise ValueError("The long control must reproduce every quoted outcome from the surge study")
        # The reverse price and funding denominator must agree with the same traded path.
        long_price = book.long_price_net_pct / 100
        ratio = (1. + long_price + AUDIT.FEE) / (1. - AUDIT.FEE) * (1. + AUDIT.SLIP) / (1. - AUDIT.SLIP)
        _, reverse = entry_returns(pd.Series("SHORT", index=book.index), 1., ratio)
        reverse -= book.long_funding_pct * (1. + AUDIT.SLIP) / (1. - AUDIT.SLIP)
        if not np.allclose(reverse, book.short_net_pct, rtol=0., atol=1e-10):
            raise ValueError("Short returns must match the independently reconstructed funding and prices")
    merged = pd.concat(books.values()).sort_index()
    annual = {str(year): {"all": scope_report(group), **{name: scope_report(rows) for name, rows in group.groupby("arm")}}
              for year, group in merged.groupby(merged.signal_at.dt.year)}
    write_json(OUT, {"source_surge_sha256": sha256(source_bytes).hexdigest(), "fee_per_side": AUDIT.FEE,
                     "slippage_per_side": AUDIT.SLIP, "verified_pricing": pricing, "pre_2025_movement_fit": move_fit,
                     "pre_2025_direction_fit": direction_fit, "heldout": scope_report(merged), "annual": annual,
                     "protocol": ("Replay the same surge contracts and exact funding ledger, allowing either direction from the same fill. "
                         "Freeze the chance of a cost-sized move and its conditional direction separately using pre-2025 hourly outcomes. "
                         "Allow entry at the predicted 55% cutoff and diagnose forced same-clock directional comparisons separately.")})
    print("Same-clock funded surge positions", len(merged), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-receipts", type=Path, required=True)
    main(parser.parse_args())
