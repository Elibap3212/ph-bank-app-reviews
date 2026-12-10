# Data

## raw/
- One Parquet file per app (named by its Play Store ID), made by `src/collect.py` on **10 December 2026**.
  Each holds the newest reviews at that time: at least 5,000 per app, and more for busy apps
  (GCash: 19,000) so every app reaches back to 11 September 2026.
- `app_info.csv`: each app's store rating, number of ratings and installs on the same day.

Only the review itself is kept: review ID, stars, text, date, app version, thumbs-up count and when the bank
replied. **Reviewer names and profile pictures are never saved.**

Running `collect.py` again will download newer reviews, so the numbers in this project won't match exactly.
That's why the downloaded files are kept here.

## processed/
- `reviews.parquet`: all apps combined, duplicates and empty reviews removed (`src/clean.py`).
- `reviews_tagged.parquet`: reviews from the 90-day window with a predicted complaint category (`src/train.py`).

## labels/
- `to_label.csv`: the 435 reviews picked for hand labeling (45 per app; PSBank only had 30).
- `suggested.csv`: first-pass labels suggested by an AI assistant, shown as hints in `src/label.py`.
- `labels.csv`: my final labels. I reviewed all 435 and changed 9 of the suggestions.
