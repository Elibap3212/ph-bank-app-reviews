"""Train a complaint classifier on the hand-labeled reviews, then tag every review.

Steps
  1. Hold out 25% of the hand labels as a test set the model never sees.
  2. Compare the model against two simple baselines on that test set.
  3. Retrain on all hand labels and tag every review in the comparison window.

Outputs
  data/processed/reviews_tagged.parquet   every in-window review with a predicted category
  reports/model_results.md                scores and per-category results
  reports/figures/05_confusion_matrix.png

Run from the project folder:  python src/train.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder

import style

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ROOT / "data" / "processed" / "reviews.parquet"
LABELS = ROOT / "data" / "labels" / "labels.csv"
OUT = ROOT / "data" / "processed" / "reviews_tagged.parquet"
REPORT = ROOT / "reports" / "model_results.md"
FIG = ROOT / "reports" / "figures" / "05_confusion_matrix.png"
SEED = 7
MIN_EXAMPLES = 10

NAMES = {
    "login": "Login & verification", "crash_slow": "Crashes & slowness",
    "transfers": "Transfers & payments", "fraud": "Fraud & security",
    "support": "Customer support", "fees_loans": "Fees & loans",
    "features": "Features & design", "praise": "Praise", "other": "Other / unclear",
}

# Baseline 2: the kind of keyword list a person might write by hand (English + Tagalog).
# Checked in this order; the first match wins.
KEYWORDS = {
    "fraud": r"scam|hack|unauthori[sz]ed|fraud|phish|nanakaw|ninakaw|stolen",
    "login": r"log ?in|otp|mpin|pin\b|verif|regist|sign ?up|biometric|fingerprint|face ?id|locked|rooted",
    "transfers": r"transfer|send|padala|cash ?in|cash ?out|bills?\b|qr|pending|refund|deduct|nawala",
    "support": r"customer service|hotline|agent|support|ticket|chat ?bot|email",
    "fees_loans": r"fee|charge|interest|tubo|loan|utang|credit limit|ggives|gloan",
    "crash_slow": r"crash|slow|bagal|lag|hang|error|maintenance|load|close|bukas",
    "features": r"feature|design|update|ads?\b|option|dark mode|ui\b",
}


def keyword_baseline(df):
    out = []
    for text, rating in zip(df["text"], df["rating"]):
        hit = next((cat for cat, pattern in KEYWORDS.items() if re.search(pattern, text)), None)
        out.append(hit or ("praise" if rating >= 4 else "other"))
    return np.array(out)


def build_model():
    """Words + character pieces of the text, plus the star rating.

    Character pieces (2 to 5 letters) help with Taglish and misspellings:
    'di makalogin', 'login', and 'log-in' all share pieces like 'log' and 'ogin'.
    """
    text_features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    features = ColumnTransformer([
        ("text", text_features, "text"),
        ("rating", OneHotEncoder(handle_unknown="ignore"), ["rating"]),
    ])
    classifier = LogisticRegression(alpha=0.2, class_weight="balanced", max_iter=3000)
    return Pipeline([("features", features), ("classifier", classifier)])


def plot_confusion(y_true, y_pred, labels):
    style.use()
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    shares = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    ax.imshow(shares, cmap=style.BLUES, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=9,
                        color="white" if shares[i, j] > 0.55 else style.INK)
    names = [NAMES[l] for l in labels]
    ax.set_xticks(range(len(labels)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("What the model said")
    ax.set_ylabel("What I labeled")
    ax.set_title("Where the model gets confused (test set)")
    fig.savefig(FIG)
    plt.close(fig)


def main():
    reviews = pd.read_parquet(REVIEWS)
    labeled = pd.read_csv(LABELS).merge(reviews, on="review_id")

    # A model can't learn a category from a handful of examples, so rare ones join "other".
    counts = labeled["label"].value_counts()
    rare = [c for c in counts.index if counts[c] < MIN_EXAMPLES and c != "other"]
    labeled["label"] = labeled["label"].replace({c: "other" for c in rare})
    X, y = labeled[["text", "rating"]], labeled["label"]
    print(f"  {len(labeled)} hand-labeled reviews"
          + (f" ({', '.join(f'{c}: {counts[c]}' for c in rare)} folded into other)" if rare else ""))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    model = build_model().fit(X_train, y_train)

    majority = y_train.mode()[0]
    results = {
        "Always guess the most common label": np.full(len(y_test), majority),
        "Keyword rules": keyword_baseline(X_test),
        "Model (TF-IDF + logistic regression)": model.predict(X_test),
    }
    rows = [(name, accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro"))
            for name, pred in results.items()]

    # A second check that doesn't depend on one lucky split.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = cross_val_score(build_model(), X, y, cv=folds, scoring="f1_macro")

    labels = [l for l in NAMES if l in set(y)]
    plot_confusion(y_test, results["Model (TF-IDF + logistic regression)"], labels)

    report = classification_report(y_test, results["Model (TF-IDF + logistic regression)"],
                                   labels=labels, target_names=[NAMES[l] for l in labels],
                                   zero_division=0)
    lines = [
        "# Model results", "",
        f"Hand-labeled reviews: {len(labeled)} "
        f"({len(y_train)} for training, {len(y_test)} held out for testing).",
        *([f"Too rare to learn, folded into Other: {', '.join(f'{NAMES[c]} ({counts[c]})' for c in rare)}."]
          if rare else []), "",
        "| Approach | Accuracy | Macro F1 |", "|---|---|---|",
        *[f"| {name} | {acc:.0%} | {f1:.2f} |" for name, acc, f1 in rows], "",
        f"5-fold cross-validation, macro F1: {cv.mean():.2f} (spread {cv.min():.2f} to {cv.max():.2f})", "",
        "Macro F1 averages the score of every category equally, so a model can't look good",
        "just by getting the common categories right.", "",
        "## Per category (test set)", "", "```", report.rstrip(), "```", "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    for name, acc, f1 in rows:
        print(f"  {name:<40} accuracy {acc:.0%}  macro F1 {f1:.2f}")
    print(f"  5-fold cross-validation macro F1: {cv.mean():.2f}")

    # Final model: learn from every hand label, then tag all reviews in the window.
    final = build_model().fit(X, y)
    window = reviews[reviews["in_window"]].copy()
    proba = final.predict_proba(window[["text", "rating"]])
    window["category"] = final.classes_[proba.argmax(axis=1)]
    window["confidence"] = proba.max(axis=1)
    window = window.merge(labeled[["review_id", "label"]].rename(columns={"label": "hand_label"}),
                          on="review_id", how="left")
    window.to_parquet(OUT, index=False)
    print(f"  tagged {len(window)} reviews -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
