"""Test causal risk-based sizing with exactly matched Binance exposure per completed pair."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_vwap_direction as direction
import score_entry_binance_candle_position_sizing as sizing
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


AUDIT = direction.AUDIT
OUT = downside.OUT.with_stem("score_entry_binance_candle_funded_online_sizing")
BASE = sizing.BASE
UPPER = 1.
LOWER = max(sizing.MINIMUM, 2 * BASE - UPPER)
DEEP_LOSS = -downside.LOSS
ROBUST_LOSS_CAP = 25.
MODEL_FIELDS = ("tail_given_loss_prior", "tail_excess_per_trade")
MODES = ("constant", "confidence", "expected_downside", "gain_relative_to_downside")
GRIDS = {"month": ["block_start"], "month_regime_side": sizing.CONTEXT}


def read_risk(args):
    book, refs, admission_digest = direction.load_book(args)
    source = downside.OUT.read_bytes()
    ledger = json.loads(source)
    published = downside.published.OUT.read_bytes()
    if (ledger["admission_report_sha256"] != admission_digest or ledger["high_score_report_sha256"] != sha256(published).hexdigest()
            or tuple(ledger[k] for k in ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes"))
            != (AUDIT.FEE, AUDIT.SLIP, 5, 240)):
        raise ValueError("The downside forecast must share the published funded four-hour baseline")
    positions = pd.DataFrame(ledger["scored_positions"])
    positions["signal_at"] = pd.to_datetime(positions.signal_at, format="ISO8601")
    keys = ["signal_at", "contract", "verdict", "cohort", "market_regime"]
    compared = book.merge(positions[[*keys, "net_pct", *MODEL_FIELDS]], on=keys, suffixes=("", "_check"), validate="one_to_one")
    if len(compared) != len(book) or not np.allclose(compared.net_pct, compared.net_pct_check, atol=1e-10, rtol=0.):
        raise ValueError("The risk forecasts and settled trade identities must match one-to-one")
    return compared.drop(columns="net_pct_check").sort_values("timestamp"), refs, sha256(source).hexdigest()


def features(rows):
    return pd.DataFrame({"starting_confidence": rows.probability * 2.,
                         "past_tail_frequency": rows.tail_given_loss_prior * 3.,
                         "past_tail_burden": np.log1p(rows.tail_excess_per_trade),
                         "short": rows.verdict.eq("SHORT").astype(float),
                         **{state: rows.market_regime.eq(state).astype(float) for state in direction.STATES}}, index=rows.index)


def estimates(book):
    history = book.loc[book.cohort.isin(direction.TRAIN_COHORTS)]
    priced, receipts = [], []
    for month, offered in book.groupby("block_start"):
        prior = AUDIT.recent(history, month).dropna(subset=list(MODEL_FIELDS))
        result = offered.assign(**dict.fromkeys(MODES, BASE))
        known = offered[list(MODEL_FIELDS)].notna().all(axis=1)
        modeled = 0
        if sizing.supported(prior):
            x = features(prior)
            due = features(offered.loc[known])
            gain = prior.net_pct.clip(0., ROBUST_LOSS_CAP)
            loss = (-prior.net_pct).clip(0., ROBUST_LOSS_CAP)
            downside_amount = loss + (loss - DEEP_LOSS).clip(lower=0.)
            if gain.gt(0.).sum() >= 4 and loss.gt(0.).sum() >= 4 and len(due):
                loss_fit = PoissonRegressor(alpha=.5).fit(x, downside_amount)
                gain_fit = PoissonRegressor(alpha=.5).fit(x, gain)
                expected_loss = loss_fit.predict(due)
                relative_loss = np.median(loss_fit.predict(x)) / expected_loss
                expected_gain = gain_fit.predict(due)
                reference_ratio = np.median(gain_fit.predict(x) / loss_fit.predict(x))
                relative_edge = expected_gain / (expected_loss * reference_ratio)
                result.loc[known, "expected_downside"] = np.clip(BASE * np.sqrt(relative_loss), LOWER, UPPER)
                result.loc[known, "gain_relative_to_downside"] = np.clip(BASE * np.sqrt(relative_edge), LOWER, UPPER)
                modeled = int(known.sum())
            result["confidence"] = (BASE * np.sqrt(offered.probability / prior.probability.median())).clip(LOWER, UPPER)
        priced.append(result)
        receipts.append({"month_kst": month.isoformat(), "prior_funded_risk_examples": len(prior),
                         "latest_training_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                         "positions_with_fitted_risk": modeled})
    return pd.concat(priced).sort_values("timestamp"), receipts


def budget(rows, mode, group_keys):
    """Set the first amount online and fill the known remainder on the next arrival in the group."""
    allocated = pd.Series(BASE, index=rows.index, dtype=float)
    equal_amount = allocated.copy()
    paired = pd.Series(False, index=rows.index)
    for _, block in rows.groupby(group_keys, sort=False, observed=True):
        ordered = block.sort_values("timestamp")
        starter, finisher = ordered.index[::2], ordered.index[1::2]
        first = ordered[mode].iloc[::2].to_numpy()
        allocated.loc[starter] = first
        allocated.loc[finisher] = 2 * BASE - first[:len(finisher)]
        paired.loc[starter[:len(finisher)]] = True
        paired.loc[finisher] = True
        if len(starter) > len(finisher):
            # No future order is assumed. An unmatched stake is matched exactly by the control.
            equal_amount.loc[starter[-1]] = first[-1]
        if not np.isclose(allocated.loc[ordered.index].sum(), equal_amount.loc[ordered.index].sum(), rtol=0., atol=1e-10):
            raise ValueError("Both arms need identical exposure in every funded group")
    if not allocated.between(LOWER - 1e-12, UPPER + 1e-12).all():
        raise ValueError("The causal pair budget must stay inside the original maximum exposure")
    return rows.assign(stake=allocated, equal_stake=equal_amount, paired=paired)


def drawdown(pnl):
    equity = np.r_[0., pnl.cumsum().to_numpy()]
    return float((np.maximum.accumulate(equity) - equity).max())


def outcome(rows):
    stake = rows.stake.sum()
    if not np.isclose(stake, rows.equal_stake.sum(), atol=1e-10, rtol=0.):
        raise ValueError("A comparison must retain both legs of completed budget pairs")
    exposure_scale = len(rows) / stake if stake else 0.
    pnl = rows.net_pct * rows.stake * exposure_scale
    flat = rows.net_pct * rows.equal_stake * exposure_scale
    actual, control = observed_target(pnl), observed_target(flat)
    if actual["wins"] != control["wins"] or actual["wins"] != int(rows.net_pct.gt(0.).sum()):
        raise ValueError("Positive sizing must preserve trade win counts")
    return {"candidate": actual, "same_budget": control, "pairs": int(rows.paired.sum()) // 2,
            "changed_sizes": int(np.count_nonzero(~np.isclose(rows.stake, rows.equal_stake, atol=1e-12, rtol=0.))),
            "notional_sum": float(stake), "net_delta_pct": float(pnl.sum() - flat.sum()),
            "max_drawdown_pct": drawdown(pnl), "same_budget_drawdown_pct": drawdown(flat),
            "deep_loss_contribution_pct": float(pnl.loc[rows.net_pct.le(-DEEP_LOSS)].sum()),
            "same_budget_deep_loss_contribution_pct": float(flat.loc[rows.net_pct.le(-DEEP_LOSS)].sum())}


def evaluate(rows):
    s = outcome(rows)
    omissions = {month.isoformat(): outcome(rows.loc[rows.block_start.ne(month)])
                 for month in sorted(rows.block_start.unique())}
    passed = (s["pairs"] >= MIN_CALIBRATION // 2 and len(omissions) >= 3 and all(
        v["candidate"]["meets_55_and_positive_net_in_this_sample"] and v["net_delta_pct"] > 0.
        for v in (s, *omissions.values())))
    return {**s, "omit_each_month": omissions, "passes_55_and_equal_notional_profit": bool(passed)}


def walk_sizes(rows, held):
    trained = rows.loc[rows.cohort.isin(direction.TRAIN_COHORTS)]
    rated, receipts = [], []
    for month, offers in held.groupby("block_start"):
        known = AUDIT.recent(trained, month)
        for (state, side), batch in offers.groupby(["market_regime", "verdict"]):
            past = known.loc[known.market_regime.eq(state) & known.verdict.eq(side)]
            qualifies = {}
            if len(past) >= MIN_CALIBRATION and past.block_start.nunique() >= 3:
                for mode in MODES[1:]:
                    result = evaluate(budget(past, mode, GRIDS["month"]))
                    if result["passes_55_and_equal_notional_profit"]:
                        qualifies[mode] = result["net_delta_pct"]
            selected = max(qualifies, key=qualifies.get) if qualifies else "constant"
            rated.append(budget(batch, selected, GRIDS["month"]).assign(sizing_mode=selected))
            receipts.append({"month_kst": month.isoformat(), "regime": state, "side": side,
                             "earlier_funded_positions": len(past), "sizing_mode": selected,
                             "last_prior_exit_kst": past.complete_at.max().isoformat() if len(past) else None})
    return pd.concat(rated).sort_values("timestamp"), receipts


def run(args):
    raw, refs, identity = read_risk(args)
    rows, trained = estimates(raw)
    test = rows.loc[rows.signal_at.ge(direction.BOUNDARY)]
    samples = {name: group for name, group in test.groupby("cohort")}
    independent = test.loc[~test.cohort.isin(direction.TRAIN_COHORTS) & test.probability.ge(TARGET)]
    if len(independent):
        samples["independent_scores_55_or_higher"] = independent
    results = {}
    for name, sample in samples.items():
        adaptive, evidence = walk_sizes(rows, sample)
        calendars = {}
        for calendar, keys in GRIDS.items():
            arms = {}
            for mode in MODES:
                funded = budget(sample, mode, keys)
                arms[mode] = evaluate(funded)
                if calendar == "month_regime_side":
                    arms[mode]["by_regime_and_side"] = {f"{state}/{side}": evaluate(scope)
                                                       for (state, side), scope in funded.groupby(["market_regime", "verdict"])}
            calendars[calendar] = arms
        results[name] = {"sizes_certified_by_previous_context": evaluate(adaptive), "previous_context_choices": evidence,
                         "calendars": calendars}
    write_json(OUT, {"recorded_at_kst": kst_now().isoformat(), "references": refs, "downside_source_sha256": identity,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "hold_minutes": 240, "entry_delay_minutes": 5,
                     "fees_applied_per_unit_of_notional": True, "base_fraction": BASE, "minimum_fraction": LOWER,
                     "maximum_fraction": UPPER, "win_floor": TARGET, "risk_fit": trained, "results": results,
                     "protocol": ("Hold every funded position and outcome fixed. Fit the expected gain and downside amount using "
                                  "prior settled positions only. The first order in each pair gets the estimated size, and the "
                                  "second gets the rest of the fixed two-order budget. The matched benchmark uses the same "
                                  "amount for any unpaired order. Reset pairing on month rollover and keep cash exposure equal "
                                  "in each compared period. Hold two funded calendars out of all risk and sizing fits.")})
    print("Verified exact paired notional budgets on", len(test), "out-of-time positions", flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", required=True, type=Path)
    run(parser.parse_args())
