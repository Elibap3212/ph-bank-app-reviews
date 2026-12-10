"""Download recent Google Play reviews of Philippine banking and e-wallet apps.

Saves one Parquet file per app in data/raw/. Reviewer names and profile pictures
are never saved, only the review itself.

Run from the project folder:  python src/collect.py
"""
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, app, reviews

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

APPS = {
    "RCBC Pulz": "com.rcbc.pulz",
    "PSBank": "ph.com.psbankonline",
    "BPI": "com.bpi.ng.app",
    "BDO Online": "ph.com.bdo.retail",
    "Metrobank": "ph.com.metrobank.mcc.mbonline",
    "UnionBank": "com.unionbankph.online",
    "Security Bank": "com.securitybank.bbx",
    "LANDBANK": "com.landbank.mobilebanking",
    "GCash": "com.globe.gcash.android",
    "Maya": "com.paymaya",
}
# Get at least MIN_REVIEWS per app, and keep going until we reach SINCE so every app
# covers the same comparison window. Busy apps like GCash need far more reviews for that.
MIN_REVIEWS = 5000
SINCE = datetime(2026, 9, 11)
MAX_REVIEWS = 20000


def fetch(app_id):
    """Page through the newest reviews, 200 at a time."""
    collected, token = [], None
    while len(collected) < MAX_REVIEWS:
        batch, token = reviews(app_id, lang="en", country="ph", sort=Sort.NEWEST,
                               count=200, continuation_token=token)
        collected.extend(batch)
        if not batch or token is None or token.token is None:
            break
        if len(collected) >= MIN_REVIEWS and batch[-1]["at"] < SINCE:
            break
    return collected


def save_app_info():
    """The star rating and install count shown on each app's store page today."""
    rows = []
    for name, app_id in APPS.items():
        info = app(app_id, lang="en", country="ph")
        rows.append({"app": name, "app_id": app_id, "store_rating": info["score"],
                     "total_ratings": info["ratings"], "installs": info["installs"]})
    pd.DataFrame(rows).to_csv(RAW / "app_info.csv", index=False, lineterminator="\n")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    save_app_info()
    for name, app_id in APPS.items():
        rows = fetch(app_id)
        df = pd.DataFrame({
            "review_id": [r["reviewId"] for r in rows],
            "app": name,
            "rating": [r["score"] for r in rows],
            "text": [r["content"] for r in rows],
            "date": [r["at"] for r in rows],
            "app_version": [r["reviewCreatedVersion"] for r in rows],
            "thumbs_up": [r["thumbsUpCount"] for r in rows],
            "bank_replied_at": [r["repliedAt"] for r in rows],
        })
        df.to_parquet(RAW / f"{app_id}.parquet", index=False)
        print(f"  {name:<14} {len(df):>5} reviews, "
              f"{df['date'].min():%b %Y} to {df['date'].max():%b %Y}")
    print(f"  downloaded on {date.today()}")


if __name__ == "__main__":
    main()
