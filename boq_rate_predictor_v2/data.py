"""Loading and splitting the BOQ history data."""

import csv
import re

from sklearn.model_selection import train_test_split

TRAIN_SHARE = 0.6
VAL_SHARE = 0.2
TEST_SHARE = 0.2


def load_history(path):
    """Read a history CSV into a list of dicts.

    Each row has item_no, description, unit, quantity and rate.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                {
                    "item_no": row["item_no"].strip(),
                    "description": row["description"].strip(),
                    "unit": row["unit"].strip(),
                    "quantity": float(row["quantity"]),
                    "rate": float(row["rate"]),
                }
            )
    return rows


def trade_of(item_no):
    """Trade group from an item number, e.g. C01 is concrete, FN03 is finishes."""
    return re.match(r"[A-Za-z]+", item_no).group(0)


def split_data(rows, seed=42):
    """Split rows into train, validation and test sets.

    The split is stratified by trade, so every trade appears in each
    set. Train gets 60 percent, validation 20 percent, test 20 percent.
    """
    trades = [trade_of(row["item_no"]) for row in rows]
    train_rows, rest_rows, _, rest_trades = train_test_split(
        rows, trades, test_size=1.0 - TRAIN_SHARE, random_state=seed, stratify=trades
    )
    val_rows, test_rows = train_test_split(
        rest_rows,
        test_size=TEST_SHARE / (VAL_SHARE + TEST_SHARE),
        random_state=seed,
        stratify=rest_trades,
    )
    return train_rows, val_rows, test_rows
