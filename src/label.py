"""Hand-label a sample of reviews in the terminal, one key per review.

The first run picks the sample (data/labels/to_label.csv). Every answer is saved
right away to data/labels/labels.csv, so you can quit and continue later.

If data/labels/suggested.csv exists (first-pass labels drafted with AI help), each
review shows its suggestion: press Enter to accept it or type a number to change it.

Run from the project folder:  python src/label.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ROOT / "data" / "processed" / "reviews.parquet"
LABELS_DIR = ROOT / "data" / "labels"
SAMPLE = LABELS_DIR / "to_label.csv"
LABELS = LABELS_DIR / "labels.csv"
SUGGESTED = LABELS_DIR / "suggested.csv"

PER_APP = 45
SEED = 7

CATEGORIES = {
    "1": ("login", "Login & verification: can't log in, MPIN, OTP, sign-up, ID verification, "
                   "account locked, 'device rooted' or 'not supported' blocks"),
    "2": ("crash_slow", "Crashes & slowness: app closes, won't load, laggy, errors, maintenance"),
    "3": ("transfers", "Transfers & payments: failed or pending transfer, missing money, bills, QR, cash in/out"),
    "4": ("fraud", "Fraud & security: unauthorized transactions, scams, hacked account"),
    "5": ("support", "Customer support: hotline, chatbot, no reply, slow to resolve a ticket"),
    "6": ("fees_loans", "Fees & loans: charges, interest, loan or credit limit issues"),
    "7": ("features", "Features & design: missing feature, confusing design, ads, unwanted changes"),
    "8": ("praise", "Praise: happy with the app, no real complaint"),
    "9": ("other", "Other / unclear"),
}
KEY_OF = {name: key for key, (name, _) in CATEGORIES.items()}
HELP = ("\n".join(f"  {k} = {desc}" for k, (_, desc) in CATEGORIES.items())
        + "\n  Enter = accept the suggestion   b = back one   ? = show this list   q = save and quit\n")


def make_sample():
    """Same number of reviews per app, so small banks are not drowned out by GCash."""
    df = pd.read_parquet(REVIEWS)
    pool = df[df["in_window"] & (df["words"] >= 3)]
    # Shuffle first, then take the first PER_APP of each app (or all, if an app has fewer).
    sample = pool.sample(frac=1, random_state=SEED).groupby("app").head(PER_APP)
    sample[["review_id", "app", "rating", "text"]].to_csv(SAMPLE, index=False, lineterminator="\n")
    return sample


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE) if SAMPLE.exists() else make_sample()
    done = pd.read_csv(LABELS) if LABELS.exists() else pd.DataFrame(columns=["review_id", "label"])
    labels = dict(zip(done["review_id"], done["label"]))
    suggested = dict(pd.read_csv(SUGGESTED).itertuples(index=False)) if SUGGESTED.exists() else {}

    print(HELP)
    rows = sample.to_dict("records")
    i = next((n for n, r in enumerate(rows) if r["review_id"] not in labels), len(rows))
    while i < len(rows):
        r = rows[i]
        print(f"[{len(labels) + 1}/{len(rows)}]  {r['app']}  {'*' * int(r['rating'])}")
        print(f"  {r['text']}")
        hint = suggested.get(r["review_id"])
        if hint:
            print(f"  suggested: {KEY_OF[hint]} = {CATEGORIES[KEY_OF[hint]][1].split(':')[0]}")
        key = input("> ").strip().lower()
        if key == "" and hint:
            key = KEY_OF[hint]
        if key == "q":
            break
        if key == "?":
            print(HELP)
            continue
        if key == "b":
            i = max(i - 1, 0)
            labels.pop(rows[i]["review_id"], None)
            continue
        if key not in CATEGORIES:
            print("  type 1-9, b, ? or q")
            continue
        labels[r["review_id"]] = CATEGORIES[key][0]
        pd.DataFrame(labels.items(), columns=["review_id", "label"]).to_csv(
            LABELS, index=False, lineterminator="\n")
        i += 1
        print()

    print(f"\n  {len(labels)} of {len(rows)} labeled, saved to {LABELS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
