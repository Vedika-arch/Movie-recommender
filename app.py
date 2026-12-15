"""Streamlit web app for the hybrid movie recommender.  Run:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

from recommender import MovieRecommender

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Loading data and building the model...")
def load_model() -> MovieRecommender:
    # cache_resource: built once per server process, not on every click
    return MovieRecommender.from_dir(DATA_DIR,min_ratings=20)
    

try:
    model = load_model()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

st.title("🎬 Movie Recommender")
st.caption(
    "Pick movies you've watched. The app blends **content similarity** (genres + tags, TF-IDF) with "
    "**collaborative filtering** (what similar viewers liked) to suggest what to watch next."
)

with st.sidebar:
    st.header("Settings")
    n = st.slider("Number of recommendations", 3, 30, 10)
    alpha = st.slider(
        "Blend: content  ⟵⟶  collaborative",
        0.0,
        1.0,
        0.5,
        0.05,
        help="0 = only genre/tag similarity, 1 = only 'viewers like you' similarity.",
    )
    combine = st.radio(
        "How to combine your picks",
        ["blend", "max", "mean"],
        format_func={
            "blend": "Balanced (recommended)",
            "max": "Best match to each pick",
            "mean": "Average of all picks",
        }.get,
        help="'Average' favours your dominant taste. 'Best match' makes sure every pick you chose "
        "contributes its closest neighbours.",
    )
    st.markdown("---")
    st.caption("Data: MovieLens ml-latest-small (GroupLens Research).")

watched = st.multiselect(
    "Movies you've watched (type to search)",
    options=model.titles,
    placeholder="e.g. Toy Story, Matrix, Inception...",
)

if not watched:
    st.info("Select at least one movie to get recommendations.")
    st.stop()

recs = model.recommend(watched, n=n, alpha=alpha, aggregate=combine)

if recs.empty:
    st.warning("No recommendations found. Try different movies.")
    st.stop()

st.subheader(f"Because you watched: {', '.join(watched)}")
st.dataframe(
    recs[["title", "genres", "avg_rating", "n_ratings", "score", "why"]],
    hide_index=True,
    column_config={
        "title": "Title",
        "genres": "Genres",
        "avg_rating": st.column_config.NumberColumn("Avg rating", format="%.2f"),
        "n_ratings": "# ratings",
        "score": st.column_config.ProgressColumn("Match", min_value=0.0, max_value=1.0, format="%.2f"),
        "why": "Why recommended",
    },
)
