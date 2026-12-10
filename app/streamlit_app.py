"""Pick a banking app and see what its users are complaining about.

Run from the project folder:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from style import BLUE  # noqa: E402
from train import NAMES  # noqa: E402

st.set_page_config(page_title="PH Bank App Reviews", layout="wide")


@st.cache_data
def load():
    tagged = pd.read_parquet(ROOT / "data" / "processed" / "reviews_tagged.parquet")
    info = pd.read_csv(ROOT / "data" / "raw" / "app_info.csv").set_index("app")
    return tagged, info


tagged, info = load()
apps = sorted(tagged["app"].unique())

st.title("What people complain about in PH banking apps")
st.caption("Google Play reviews from 11 Sep to 10 Dec 2026. Complaint categories come from a classifier "
           "trained on reviews I labeled by hand, so they are estimates.")

app = st.selectbox("Banking app", apps, index=apps.index("RCBC Pulz") if "RCBC Pulz" in apps else 0)
df = tagged[tagged["app"] == app]
unhappy = df[df["rating"] <= 2]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews (90 days)", f"{len(df):,}")
c2.metric("Average stars (90 days)", f"{df['rating'].mean():.1f}",
          f"{df['rating'].mean() - info.loc[app, 'store_rating']:+.1f} vs store rating", delta_color="normal")
c3.metric("1-star reviews", f"{(df['rating'] == 1).mean():.0%}")
c4.metric("Unhappy reviews the bank replied to", f"{unhappy['bank_replied'].mean():.0%}" if len(unhappy) else "n/a")

left, right = st.columns(2)

with left:
    st.subheader("What the complaints are about")
    complaints = df[(df["rating"] <= 3) & ~df["category"].isin(["praise", "other"])]
    mix = (complaints["category"].map(NAMES).value_counts(normalize=True) * 100).round(1)
    st.bar_chart(mix.rename("% of complaints"), color=BLUE, horizontal=True)
    st.caption(f"Based on {len(complaints):,} reviews with 1 to 3 stars.")

with right:
    st.subheader("Average stars per week")
    weekly = df.set_index("date")["rating"].resample("W").mean().rename("Average stars")
    st.line_chart(weekly, color=BLUE)

st.subheader("Read the reviews")
pick = st.selectbox("Category", [NAMES[c] for c in NAMES if c in set(df["category"])])
code = next(c for c, name in NAMES.items() if name == pick)
show = df[df["category"] == code].sort_values("date", ascending=False)
st.dataframe(
    show[["date", "rating", "text", "confidence"]].rename(columns={
        "date": "Date", "rating": "Stars", "text": "Review", "confidence": "Model confidence"}),
    hide_index=True, width="stretch",
    column_config={"Model confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                   "Date": st.column_config.DateColumn(format="MMM D, YYYY")},
)
