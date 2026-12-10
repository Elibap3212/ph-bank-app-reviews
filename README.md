# What people complain about in PH banking apps

I collected 62,000 Google Play reviews of 10 Philippine banking and e-wallet apps, labeled 435 of them by
hand, and trained a classifier to sort the rest by complaint. The short version: **about 86% of complaints
are about logging in or the app crashing.** Transfers, fees and customer service barely come up.

![What each app's complaints are about](reports/figures/03_complaint_mix.png)

## Why I made this
Banking apps are now how most people use their bank, and app store reviews are one of the few places where
customers say exactly what went wrong, in their own words. GCash alone gets over 150 reviews a day, which
is far more than anyone can read. I wanted to see what people actually complain about, whether the banks
respond, and how far a simple model could go in sorting the reviews automatically.

Apps covered: **RCBC Pulz, PSBank, BPI, BDO Online, Metrobank, UnionBank, Security Bank, LANDBANK**, plus
**GCash and Maya** for comparison.

## What I found

| # | Finding | What a bank could do with it |
|---|---|---|
| 1 | **Login and crashes are 86% of complaints** (1 to 3-star reviews, last 90 days). Every app is between 67% and 88%. | Spend the next round of fixes on login, OTP and app stability before new features. |
| 2 | **LANDBANK's biggest problem is its own security check.** 65% of its complaints are about login or verification, and about a third of those are people blocked for "rooted phone" or "developer options" who say that's not true. | Review the device check for false alarms, and tell users exactly what to turn off. |
| 3 | **RCBC Pulz's July update went badly.** After version 26.4.0 came out on 15 July 2026, reviews jumped from about 40 a week to 100 to 300 a day, and 62% mentioned crashes or the app not opening. | Watch daily review counts after every release. It's free and it reacted within a day. |
| 4 | **Replying isn't the same as fixing.** Metrobank, RCBC, Security Bank and PSBank reply to almost every unhappy review. GCash, UnionBank and LANDBANK almost never do. But Metrobank still averages 1.4 stars. | Use replies to collect details, then track whether the problem actually gets fixed. |
| 5 | **Store ratings can jump when customers are asked to rate.** Security Bank's weekly average swings between about 1.5 and 4.5 stars, with the high weeks full of general praise like "friendly staff" and "my money is safe". | Judge the app by longer reviews and by complaint trends, not the headline rating. |

![RCBC Pulz update](reports/figures/04_bad_update.png)

![Reply rate per bank](reports/figures/02_reply_rate.png)

![Store rating vs recent reviews](reports/figures/01_store_vs_recent.png)

The full analysis, with more charts and real example reviews, is in
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## How I did it

1. **Collect** (`src/collect.py`). Downloaded the newest reviews of each app with the `google-play-scraper`
   library on 10 December 2026. I kept going until every app reached back to 11 September, so all apps are
   compared over the same 90 days. GCash alone needed 19,000 reviews for that.
2. **Clean** (`src/clean.py`). Removed duplicates and empty reviews, and worked out whether and how fast the
   bank replied.
3. **Label** (`src/label.py`). Picked 45 random reviews per app (PSBank only had 30) and sorted each one into
   one of 9 categories in a small terminal tool. To speed this up, I had an AI assistant suggest a first-pass
   label for each review. Then I went through all 435 myself, accepted or changed each one, and changed 9.
   The rule I followed: label the reason someone is unhappy, not the star rating.
4. **Train** (`src/train.py`). A TF-IDF + logistic regression model that reads both whole words and short
   pieces of words (which helps with Taglish and misspellings like "di makalogin"), plus the star rating.
   I tested it on 109 labeled reviews it never saw during training.
5. **Analyze** (`notebooks/analysis.ipynb`) and **show** it in a small Streamlit app (`app/streamlit_app.py`)
   where you can pick a bank and read its reviews by category.

## How good is the model?

| Approach | Accuracy | Macro F1 |
|---|---|---|
| Always guess the most common label | 28% | 0.06 |
| Keyword rules (a list of words like "otp", "crash", "transfer") | 58% | 0.48 |
| **My model** | **73%** | **0.57** |

The model beats a hand-written keyword list by a wide margin, and it's good at the categories that matter
most here: login (F1 0.75), crashes (0.71) and praise (0.89). It's bad at fees and loans, where I only had
12 examples, and fraud had just 2, so I folded it into "Other". The category shares in this project are
estimates, but the main finding (login and crashes dominate) holds up because those are the categories the
model gets right most often. Full results are in [`reports/model_results.md`](reports/model_results.md).

![Confusion matrix](reports/figures/05_confusion_matrix.png)

## How to run
Requires Python 3.11 or newer (tested on 3.12).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python src/clean.py              # rebuilds data/processed/reviews.parquet from data/raw/
python src/train.py              # trains the model and tags every review
jupyter notebook notebooks/analysis.ipynb
streamlit run app/streamlit_app.py
```

`python src/collect.py` downloads fresh reviews, but that replaces the files in `data/raw/` with newer
reviews, so the numbers won't match mine anymore. The downloaded data is in the repo for that reason.

## Limitations
- **Only written Google Play reviews.** No App Store, and no star-only ratings. Unhappy people are more likely
  to write a review, so this tells you what people complain about, not how all customers feel.
- **I can't confirm causes.** App versions and the review text point to likely explanations (a bad update, a
  rating prompt), but only the banks know for sure.
- **The model is wrong about 1 in 4 times**, mostly mixing up login problems and crashes, which honestly
  overlap a lot ("the app closes when I log in").
- **435 labels is small.** More labels for the rare categories (fees, support, fraud) would help the most.
- **PSBank had only 37 reviews** in the 90-day window, so its numbers swing a lot.

## Data and privacy
Reviews are public, but I still don't store reviewer names or profile pictures, only the review text, stars,
date, app version and whether the bank replied. Details are in [`data/README.md`](data/README.md).

## Repository guide
```
data/raw/          downloaded reviews (one file per app) and each app's store rating
data/processed/    cleaned and tagged reviews
data/labels/       the 435 reviews I labeled, the AI suggestions, and my final labels
src/               collect, clean, label and train scripts
notebooks/         analysis notebook
app/               Streamlit app
reports/           model results and charts
```

## Authorship and assistance
Built by **Janus Eli C. Maño**, BS Computer Science (Data Science).

I used Claude (an AI assistant) to help write the code, suggest first-pass labels and draft the analysis.
I chose the project and the apps, checked every label, ran every step myself, checked each finding against the
data, and can explain every line of the code.

## License
MIT
