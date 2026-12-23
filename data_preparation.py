"""Load and validate paired LOBSTER message/orderbook CSV files.

Expected folder layout:
    week5_task/
        data_preparation.py
        data/raw/*_message_10.csv
        data/raw/*_orderbook_10.csv

Only data ingestion and quality checks live here. No alpha features or
future-looking labels are created. Original CSVs are never modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "raw"
DEFAULT_OUTPUT_DIR = BASE_DIR / "data_preparation_results"

MESSAGE_COLUMNS = ["time", "event_type", "order_id", "size", "price", "direction"]
EVENT_TYPES = {
    1: "New limit order",
    2: "Partial cancellation",
    3: "Total deletion",
    4: "Visible execution",
    5: "Hidden execution",
    6: "Cross trade",
    7: "Trading halt / resume",
}
PRICE_SCALE = 10_000
# LOBSTER uses sentinel values for missing depth in some requests.
DUMMY_PRICE_ABS = 9_999_999_999


def book_columns(levels: int) -> list[str]:
    """LOBSTER book column order: ask price/size, bid price/size per level."""
    if levels < 1:
        raise ValueError("levels must be >= 1")
    return [
        f"{field}_{level}"
        for level in range(1, levels + 1)
        for field in ("ask_price", "ask_size", "bid_price", "bid_size")
    ]


def find_files(data_dir: Path, levels: int) -> tuple[Path, Path]:
    """Discover precisely one matched file pair; never pair different dates."""
    candidates = sorted(data_dir.glob(f"*_message_{levels}.csv"))
    pairs = []
    for message_file in candidates:
        book_file = message_file.with_name(
            message_file.name.replace(f"_message_{levels}.csv", f"_orderbook_{levels}.csv")
        )
        if book_file.is_file():
            pairs.append((message_file, book_file))
    if len(pairs) != 1:
        raise FileNotFoundError(
            f"Expected exactly one matched {levels}-level LOBSTER CSV pair in {data_dir}; "
            f"found {len(pairs)}. Keep one symbol/day here or specify --data-dir."
        )
    return pairs[0]


def load_lobster_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    levels: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read matched CSVs, preserve order and align by event-row index.

    Price columns are converted to USD; invalid/unavailable book levels
    are represented as NA. Message 'direction' is resting-order side,
    NOT the aggressor side for executions (types 4/5).
    """
    data_dir = Path(data_dir)
    message_file, book_file = find_files(data_dir, levels)

    messages = pd.read_csv(message_file, header=None, names=MESSAGE_COLUMNS)
    orderbook = pd.read_csv(book_file, header=None, names=book_columns(levels))
    if len(messages) != len(orderbook):
        raise ValueError(
            f"Rows not aligned: {len(messages):,} messages vs "
            f"{len(orderbook):,} orderbook states."
        )
    if messages.empty:
        raise ValueError("LOBSTER files are empty.")

    # Disallow silently accepting malformed CSVs.
    for name, frame in (("message", messages), ("orderbook", orderbook)):
        if frame.isna().all(axis=1).any():
            raise ValueError(f"{name} file contains a fully empty row.")

    messages["time"] = pd.to_numeric(messages["time"], errors="raise")
    for column in MESSAGE_COLUMNS[1:]:
        messages[column] = pd.to_numeric(messages[column], errors="raise")
    # Keep message prices separate from book quotes, in USD.
    messages["price"] = messages["price"] / PRICE_SCALE
    # Events are in chronological file order. Equal timestamps are valid.

    for level in range(1, levels + 1):
        for side in ("ask", "bid"):
            p_col = f"{side}_price_{level}"
            s_col = f"{side}_size_{level}"
            raw_price = pd.to_numeric(orderbook[p_col], errors="raise")
            orderbook[s_col] = pd.to_numeric(orderbook[s_col], errors="raise")
            invalid = (
                (orderbook[s_col] <= 0)
                | (raw_price <= 0)
                | (raw_price.abs() >= DUMMY_PRICE_ABS)
            )
            orderbook[p_col] = (raw_price / PRICE_SCALE).mask(invalid)

    return messages, orderbook


def quality_checks(messages: pd.DataFrame, orderbook: pd.DataFrame, levels: int) -> dict:
    """Summarise data quality without changing or removing observations."""
    time = messages["time"]
    best_bid, best_ask = orderbook["bid_price_1"], orderbook["ask_price_1"]
    valid_top = best_bid.notna() & best_ask.notna()
    spread = best_ask - best_bid
    event_counts = messages["event_type"].value_counts().sort_index()
    n = len(messages)
    missing_by_level = {
        str(k): int((orderbook[f"ask_price_{k}"].isna() |
                     orderbook[f"bid_price_{k}"].isna()).sum())
        for k in range(1, levels + 1)
    }
    return {
        "rows": n,
        "message_columns": len(MESSAGE_COLUMNS),
        "orderbook_columns": len(orderbook.columns),
        "matched_rows": n == len(orderbook),
        "monotonic_time": bool(time.is_monotonic_increasing),
        "duplicate_timestamp_rows": int(time.duplicated().sum()),
        "first_time_seconds": float(time.iloc[0]),
        "last_time_seconds": float(time.iloc[-1]),
        "null_message_cells": int(messages.isna().sum().sum()),
        "null_orderbook_cells_including_unavailable_levels": int(orderbook.isna().sum().sum()),
        "missing_top_of_book_rows": int((~valid_top).sum()),
        "crossed_book_rows": int((valid_top & (spread < 0)).sum()),
        "locked_book_rows": int((valid_top & (spread == 0)).sum()),
        "nonpositive_message_size_rows": int((messages["size"] <= 0).sum()),
        "unknown_event_type_rows": int((~messages["event_type"].isin(EVENT_TYPES)).sum()),
        "event_counts": {str(int(k)): int(v) for k, v in event_counts.items()},
        "unavailable_book_levels_by_level": missing_by_level,
    }


def save_quality_report(report: dict, output_dir: Path) -> Path:
    import json

    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "data_quality_report.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="LOBSTER data ingestion and quality checks")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--levels", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    messages, orderbook = load_lobster_data(args.data_dir, args.levels)
    report = quality_checks(messages, orderbook, args.levels)
    report_path = save_quality_report(report, args.output_dir)

    print(f"Messages: {report['rows']:,} rows x {report['message_columns']} columns")
    print(f"Orderbook: {len(orderbook):,} rows x {report['orderbook_columns']} columns")
    print(f"Rows aligned: {report['matched_rows']}")
    print(f"Chronological timestamps: {report['monotonic_time']}")
    print(f"Repeated timestamps (valid at high frequency): {report['duplicate_timestamp_rows']:,}")
    print(f"Time span: {report['first_time_seconds']:.6f} to {report['last_time_seconds']:.6f} seconds after midnight")
    print(f"Missing top-of-book rows: {report['missing_top_of_book_rows']:,}")
    print(f"Crossed / locked book rows: {report['crossed_book_rows']:,} / {report['locked_book_rows']:,}")
    print("\nEvent type counts:")
    for code, count in report["event_counts"].items():
        print(f"  {code}: {EVENT_TYPES.get(int(code), 'Unknown')} = {count:,}")
    print("\nFirst five messages (price USD):")
    print(messages.head().to_string(index=False))
    print("\nFirst five top-of-book observations (price USD):")
    print(orderbook[["bid_price_1", "bid_size_1", "ask_price_1", "ask_size_1"]].head().to_string(index=False))
    print(f"\nSaved quality report: {report_path}")
    if not report["monotonic_time"] or report["crossed_book_rows"]:
        print("WARNING: Review time ordering or crossed quotes before further analysis.")


if __name__ == "__main__":
    main()
