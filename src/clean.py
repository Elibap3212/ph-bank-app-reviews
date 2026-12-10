"""Combine the raw review files into one clean table.

Output: data/processed/reviews.parquet

Run from the project folder:  python src/clean.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Same 90 days for every app, so the comparisons are fair (see collect.py).
WINDOW_START = pd.Timestamp("2026-09-11")
WINDOW_END = pd.Timestamp("2026-12-10")


def normalize(text):
    """Lowercase and squeeze spaces. Emojis and Taglish are kept, they carry meaning."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("*.parquet"))], ignore_index=True)
    before = len(df)

    df = df.drop_duplicates("review_id")
    df["text"] = df["text"].fillna("").map(normalize)
    df = df[df["text"].str.len() > 0]
    df["date"] = pd.to_datetime(df["date"])
    df["words"] = df["text"].str.split().str.len()
    df["bank_replied"] = df["bank_replied_at"].notna()
    # Play Store keeps the review's latest edit date, so a review edited after the bank
    # replied shows a negative reply time. Those are left blank.
    hours = (pd.to_datetime(df["bank_replied_at"]) - df["date"]).dt.total_seconds() / 3600
    df["reply_hours"] = hours.where(hours >= 0)
    df["in_window"] = df["date"].between(WINDOW_START, WINDOW_END + pd.Timedelta(days=1))

    df = df.drop(columns="bank_replied_at").sort_values(["app", "date"]).reset_index(drop=True)
    df.to_parquet(OUT / "reviews.parquet", index=False)

    print(f"  {before} raw reviews -> {len(df)} after removing duplicates and empty reviews")
    print(f"  {df['in_window'].sum()} are inside the comparison window "
          f"({WINDOW_START:%d %b} to {WINDOW_END:%d %b %Y})")


if __name__ == "__main__":
    main()
