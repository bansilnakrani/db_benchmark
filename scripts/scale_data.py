#!/usr/bin/env python3
"""Scale the DataCo seed CSV and export shuffled milestone snapshots."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
INPUT_PATH = DATA_DIR / "dataco_seed.csv"
TARGET_ROWS = 10_000_000
BATCH_SIZE = 250_000
RANDOM_SEED = 42

DATE_COLUMN = "order date (DateOrders)"
SALES_COLUMN = "Sales"
QUANTITY_COLUMN = "Order Item Quantity"

REQUIRED_COLUMNS = (
    "Order Id",
    "Order Item Id",
    "Product Card Id",
    "Category Name",
    DATE_COLUMN,
    "Order Region",
    QUANTITY_COLUMN,
    SALES_COLUMN,
)

SNAPSHOTS = (
    (100_000, "data_100k.csv"),
    (1_000_000, "data_1M.csv"),
    (2_500_000, "data_2.5M.csv"),
    (5_000_000, "data_5M.csv"),
    (7_500_000, "data_7.5M.csv"),
    (10_000_000, "data_10M.csv"),
)


def load_seed() -> pd.DataFrame:
    """Load only benchmark columns and validate fields used in jittering."""
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Seed CSV was not found: {INPUT_PATH}")

    # Selecting columns during parsing is equivalent to dropping every other
    # column, while avoiding the memory and parsing cost of unused source data.
    seed = pd.read_csv(
        INPUT_PATH,
        encoding="latin1",
        usecols=list(REQUIRED_COLUMNS),
        low_memory=False,
    )

    if seed.empty:
        raise ValueError(f"Seed CSV contains no data rows: {INPUT_PATH}")

    parsed_dates = pd.to_datetime(seed[DATE_COLUMN], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates:
        raise ValueError(
            f"{DATE_COLUMN!r} contains {invalid_dates} missing or invalid values."
        )
    seed[DATE_COLUMN] = parsed_dates

    numeric_sales = pd.to_numeric(seed[SALES_COLUMN], errors="coerce")
    invalid_sales = int(numeric_sales.isna().sum())
    if invalid_sales:
        raise ValueError(
            f"{SALES_COLUMN!r} contains {invalid_sales} missing or invalid values."
        )
    seed[SALES_COLUMN] = numeric_sales.astype(np.float64)

    return seed.loc[:, REQUIRED_COLUMNS]


def main() -> None:
    started_at = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed = load_seed()
    seed_rows = len(seed)

    # This permutation defines the order of the complete 10-million-row
    # shuffled result. Applying it in batches keeps peak memory bounded.
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled_row_ids = rng.permutation(TARGET_ROWS)

    final_paths = {
        row_count: DATA_DIR / filename for row_count, filename in SNAPSHOTS
    }
    temporary_paths = {
        row_count: path.with_suffix(path.suffix + ".tmp")
        for row_count, path in final_paths.items()
    }

    # Remove only stale temporary outputs from an earlier interrupted run.
    for path in temporary_paths.values():
        if path.exists():
            path.unlink()

    for batch_start in range(0, TARGET_ROWS, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, TARGET_ROWS)
        row_ids = shuffled_row_ids[batch_start:batch_end]

        # Each generated row maps to a seed row without iterating over rows.
        batch = seed.iloc[row_ids % seed_rows].reset_index(drop=True)
        batch["Order Id"] = row_ids + 1
        batch["Order Item Id"] = row_ids + 1
        batch[DATE_COLUMN] = batch[DATE_COLUMN] + pd.to_timedelta(
            rng.integers(-365, 366, size=len(row_ids)), unit="D"
        )
        batch[QUANTITY_COLUMN] = rng.integers(1, 11, size=len(row_ids))
        batch[SALES_COLUMN] = (
            batch[SALES_COLUMN].to_numpy(dtype=np.float64)
            * rng.uniform(0.5, 1.5, size=len(row_ids))
        ).round(2)

        # Each milestone is an exact prefix of the same globally shuffled
        # dataset. Only the current batch is held in memory.
        for row_count, _ in SNAPSHOTS:
            rows_to_write = min(batch_end, row_count) - batch_start
            if rows_to_write <= 0:
                continue

            batch.iloc[:rows_to_write].to_csv(
                temporary_paths[row_count],
                mode="w" if batch_start == 0 else "a",
                header=batch_start == 0,
                index=False,
            )

        print(f"Generated and wrote rows {batch_start + 1:,}-{batch_end:,}")

    # Replace published snapshots only after every temporary export completed.
    for row_count, _ in SNAPSHOTS:
        os.replace(temporary_paths[row_count], final_paths[row_count])
        print(f"Created {final_paths[row_count]} ({row_count:,} rows)")

    elapsed = time.perf_counter() - started_at
    print(
        f"Finished scaling {seed_rows:,} seed rows to {TARGET_ROWS:,} rows "
        f"in {elapsed:.1f} seconds."
    )


if __name__ == "__main__":
    main()
