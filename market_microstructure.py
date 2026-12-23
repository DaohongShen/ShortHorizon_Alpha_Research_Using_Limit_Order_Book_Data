"""Part 1: Market Microstructure Analysis, LOBSTER event-level data.

Run from anywhere: python week5_task/market_microstructure.py
Requires data_preparation.py beside this file and matched CSVs in data/raw.

This is descriptive, not a predictive model or executable strategy.
All feature columns use information available at or before each event row.
The *next_move* columns are future outcomes used ONLY for retrospective
summary tables, never included in the saved feature dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preparation import DEFAULT_DATA_DIR, load_lobster_data

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "market_microstructure_results"


def trailing_event_sum(times: np.ndarray, values: np.ndarray, seconds: float) -> np.ndarray:
    """Inclusive trailing clock-time window, in original event order.

    Duplicate timestamps are legitimate: rows at a shared timestamp are
    processed in recorded order, not deduplicated or aggregated using future rows.
    """
    if seconds <= 0:
        raise ValueError("window seconds must be positive")
    start = np.searchsorted(times, times - seconds, side="left")
    cumsum = np.concatenate(([0.0], np.cumsum(values.astype(np.float64))))
    return cumsum[1:] - cumsum[start]


def calculate_features(
    messages: pd.DataFrame,
    orderbook: pd.DataFrame,
    levels: int = 10,
    flow_window_s: float = 1.0,
    rv_window_s: float = 10.0,
) -> pd.DataFrame:
    """Create causal, event-time features. Units are documented in column names."""
    if len(messages) != len(orderbook) or not messages["time"].is_monotonic_increasing:
        raise ValueError("Input files must be aligned and chronologically ordered")
    times = messages["time"].to_numpy(dtype=float)
    bid = orderbook["bid_price_1"].to_numpy(dtype=float)
    ask = orderbook["ask_price_1"].to_numpy(dtype=float)
    vb = orderbook["bid_size_1"].to_numpy(dtype=float)
    va = orderbook["ask_size_1"].to_numpy(dtype=float)
    mid = (bid + ask) / 2
    spread = ask - bid
    denom = vb + va
    with np.errstate(divide="ignore", invalid="ignore"):
        micro = np.where(denom > 0, (ask * vb + bid * va) / denom, np.nan)
        top_imbalance = np.where(denom > 0, (vb - va) / denom, np.nan)
        relative_spread_bps = np.where(mid > 0, spread / mid * 1e4, np.nan)

    bid_depth = np.zeros(len(messages), dtype=float)
    ask_depth = np.zeros(len(messages), dtype=float)
    for level in range(1, levels + 1):
        # An unavailable depth level has no quoted volume.
        bid_depth += orderbook[f"bid_size_{level}"].fillna(0).clip(lower=0).to_numpy(dtype=float)
        ask_depth += orderbook[f"ask_size_{level}"].fillna(0).clip(lower=0).to_numpy(dtype=float)
    total_depth = bid_depth + ask_depth
    with np.errstate(divide="ignore", invalid="ignore"):
        depth_imbalance = np.where(total_depth > 0, (bid_depth - ask_depth) / total_depth, np.nan)

    event = messages["event_type"].to_numpy()
    resting_side = messages["direction"].to_numpy()
    size = messages["size"].to_numpy(dtype=float)
    trades = np.isin(event, [4, 5])
    # LOBSTER direction describes the RESTING side; the aggressor is opposite.
    aggressor_sign = np.where(trades, -resting_side, 0)
    signed_trade = size * aggressor_sign
    buy_volume = np.where(aggressor_sign == 1, size, 0.0)
    sell_volume = np.where(aggressor_sign == -1, size, 0.0)
    buy_rolling = trailing_event_sum(times, buy_volume, flow_window_s)
    sell_rolling = trailing_event_sum(times, sell_volume, flow_window_s)
    signed_rolling = trailing_event_sum(times, signed_trade, flow_window_s)
    trade_rolling = buy_rolling + sell_rolling
    with np.errstate(divide="ignore", invalid="ignore"):
        trade_flow_imbalance = np.where(trade_rolling > 0, signed_rolling / trade_rolling, np.nan)

    # Event intensity: number of messages per second in a trailing window.
    arrivals = trailing_event_sum(times, (event == 1).astype(float), flow_window_s) / flow_window_s
    cancellations = trailing_event_sum(times, np.isin(event, [2, 3]).astype(float), flow_window_s) / flow_window_s

    # Trailing realised volatility: sqrt(sum of squared log mid-price changes)
    # within the trailing window. No annualisation and no future observations.
    safe_mid = np.where(mid > 0, mid, np.nan)
    log_mid = np.log(safe_mid)
    log_ret = np.diff(log_mid, prepend=log_mid[0])
    log_ret[0] = 0.0
    # If quotes invalid, avoid contaminating cumulative RV; leave corresponding RV NA.
    nonfinite = ~np.isfinite(log_ret)
    sq_ret = np.where(nonfinite, 0.0, log_ret ** 2)
    rv = np.sqrt(trailing_event_sum(times, sq_ret, rv_window_s)) * 1e4
    rv[~np.isfinite(log_mid)] = np.nan

    data = pd.DataFrame({
        "time_seconds": times,
        "event_type": event,
        "mid_price_usd": mid,
        "spread_usd": spread,
        "relative_spread_bps": relative_spread_bps,
        "microprice_usd": micro,
        "microprice_minus_mid_usd": micro - mid,
        "top_book_imbalance": top_imbalance,
        "depth_imbalance": depth_imbalance,
        "total_depth_shares": total_depth,
        "signed_trade_volume_shares": signed_trade,
        "rolling_signed_volume_shares": signed_rolling,
        "trade_flow_imbalance": trade_flow_imbalance,
        "order_arrival_intensity_per_s": arrivals,
        "cancellation_intensity_per_s": cancellations,
        "realised_volatility_bps": rv,
    })
    return data


FEATURES = [
    "mid_price_usd", "spread_usd", "relative_spread_bps",
    "microprice_usd", "microprice_minus_mid_usd", "top_book_imbalance",
    "depth_imbalance", "signed_trade_volume_shares",
    "rolling_signed_volume_shares", "trade_flow_imbalance",
    "order_arrival_intensity_per_s", "cancellation_intensity_per_s",
    "realised_volatility_bps",
]


def next_nonzero_mid_move(mid: np.ndarray) -> np.ndarray:
    """Outcome: sign of price in the next DIFFERENT mid-price run.

    Rows in the last constant-price run have no observed next move and are NA.
    This retrospective label must not be used as a feature.
    """
    n = len(mid)
    if n == 0:
        return np.array([], dtype=float)
    starts = np.r_[0, np.flatnonzero(mid[1:] != mid[:-1]) + 1]
    next_price = np.full(len(starts), np.nan)
    next_price[:-1] = mid[starts[1:]]
    group = np.searchsorted(starts, np.arange(n), side="right") - 1
    result = np.sign(next_price[group] - mid)
    return result


def descriptive_analysis(features: pd.DataFrame, output_dir: Path) -> None:
    """Generate distributions, price-move conditioning and liquidity/volatility regimes."""
    # Describe all 13 feature columns, including missing counts.
    stats = features[FEATURES].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    stats.insert(0, "missing_count", features[FEATURES].isna().sum())
    stats.to_csv(output_dir / "feature_summary.csv", float_format="%.8g")

    # Future dependent label is used only in summary analysis, not feature export.
    future_direction = next_nonzero_mid_move(features["mid_price_usd"].to_numpy())
    category = pd.Series(future_direction).map({-1.0: "Next move down", 1.0: "Next move up"})
    cols = ["top_book_imbalance", "depth_imbalance", "microprice_minus_mid_usd",
            "trade_flow_imbalance", "rolling_signed_volume_shares", "relative_spread_bps"]
    by_move = features[cols].groupby(category, sort=True).agg(["mean", "median", "count"])
    by_move.to_csv(output_dir / "features_before_next_mid_move.csv")

    # The definitions are within-day quartiles, descriptive not regime forecasts.
    # Larger total depth -> greater displayed liquidity.
    liquidity = pd.qcut(features["total_depth_shares"].rank(method="first"), 4,
                        labels=["Q1_low_depth", "Q2", "Q3", "Q4_high_depth"])
    volatility = pd.qcut(features["realised_volatility_bps"].rank(method="first"), 4,
                         labels=["Q1_low_vol", "Q2", "Q3", "Q4_high_vol"])
    regime_cols = ["spread_usd", "top_book_imbalance", "depth_imbalance",
                   "trade_flow_imbalance", "order_arrival_intensity_per_s",
                   "cancellation_intensity_per_s", "realised_volatility_bps"]
    for regime_name, regime in (("liquidity", liquidity), ("volatility", volatility)):
        means = features[regime_cols].groupby(regime, observed=True).agg(["mean", "median", "count"])
        means.to_csv(output_dir / f"{regime_name}_regime_summary.csv")

    # Figures: event-level price, distribution of top-book imbalance, and pre-move means.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(features["time_seconds"] / 3600, features["mid_price_usd"], linewidth=0.6)
    ax.set(xlabel="Time of day (hours)", ylabel="Mid price (USD)", title="Mid price — AAPL LOBSTER sample")
    fig.tight_layout()
    fig.savefig(output_dir / "mid_price.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(features["top_book_imbalance"].dropna(), bins=60)
    ax.set(xlabel="Top-of-book imbalance", ylabel="Number of event observations",
           title="Top-of-book imbalance distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "top_book_imbalance_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    means = features["top_book_imbalance"].groupby(category).mean()
    means.plot.bar(ax=ax, rot=0)
    ax.set(xlabel="Next nonzero mid-price move (retrospective)",
           ylabel="Mean top-of-book imbalance", title="Imbalance before next mid-price move")
    fig.tight_layout()
    fig.savefig(output_dir / "imbalance_before_next_move.png", dpi=160)
    plt.close(fig)

    print("\nFeature summary (selected variables):")
    print(stats.loc[["spread_usd", "top_book_imbalance", "depth_imbalance",
                     "trade_flow_imbalance", "realised_volatility_bps"],
                    ["count", "mean", "50%", "missing_count"]].to_string())
    print("\nMean top-of-book imbalance before the next nonzero mid-price move:")
    print(means.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="LOBSTER Part 1 — Market Microstructure")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--levels", type=int, default=10)
    parser.add_argument("--flow-window", type=float, default=1.0, help="Trailing flow window, seconds")
    parser.add_argument("--rv-window", type=float, default=10.0, help="Trailing realised-vol window, seconds")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading LOBSTER data...")
    messages, orderbook = load_lobster_data(args.data_dir, args.levels)
    features = calculate_features(messages, orderbook, args.levels, args.flow_window, args.rv_window)
    if (features["spread_usd"] < 0).any():
        raise ValueError("Crossed quotes detected; inspect input data")
    # Keep output data usable without pyarrow; gzip reduces CSV size.
    path = args.output_dir / "microstructure_features.csv.gz"
    features.to_csv(path, index=False, compression="gzip")
    descriptive_analysis(features, args.output_dir)
    print(f"\nProcessed {len(features):,} event rows. Saved features to {path}")
    print(f"Saved tables and PNG charts in {args.output_dir}")
    print("Reminder: one-day sample; retrospective event-level summaries are not OOS alpha evidence.")


if __name__ == "__main__":
    main()
