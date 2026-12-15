import numpy as np
import pandas as pd
import pytest

from recommender import MovieRecommender
from recommender.evaluate import run_evaluation


@pytest.fixture(scope="module")
def data():
    """12 movies in 3 genre groups; 30 users, each loves one group and dislikes the rest."""
    groups = {"Action": "A", "Sci-Fi": "S", "Romance": "R"}
    movies = []
    mid = 1
    for genre, prefix in groups.items():
        for j in range(1, 5):
            movies.append({"movieId": mid, "title": f"{prefix}{j} (2000)", "genres": genre})
            mid += 1
    movies = pd.DataFrame(movies)

    rng = np.random.default_rng(0)
    rows = []
    for u in range(30):
        fav = list(groups)[u % 3]
        for t, (_, m) in enumerate(movies.iterrows()):
            rating = 5.0 if m["genres"] == fav else 1.0
            rating = float(np.clip(rating + rng.choice([-0.5, 0, 0.5]), 0.5, 5))
            rows.append({"userId": u, "movieId": m["movieId"], "rating": rating, "timestamp": 1000 + t})
    return movies, pd.DataFrame(rows)


@pytest.fixture(scope="module")
def model(data):
    movies, ratings = data
    return MovieRecommender(movies, ratings, min_ratings=10)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_recommends_same_group(model, alpha):
    recs = model.recommend(["S1 (2000)"], n=3, alpha=alpha)
    assert set(recs["title"]) == {"S2 (2000)", "S3 (2000)", "S4 (2000)"}


def test_excludes_watched_and_respects_n(model):
    recs = model.recommend(["A1 (2000)", "A2 (2000)"], n=5)
    assert len(recs) == 5
    assert not {"A1 (2000)", "A2 (2000)"} & set(recs["title"])


def test_exclude_argument(model):
    recs = model.recommend(["A1 (2000)"], n=11, exclude=["A2 (2000)"])
    assert "A2 (2000)" not in set(recs["title"])


def test_case_insensitive_title(model):
    assert model.recommend(["a1 (2000)"], n=1).shape[0] == 1


def test_unknown_title_raises_with_hint(model):
    with pytest.raises(KeyError, match="not found"):
        model.recommend(["Does Not Exist"])


def test_empty_input_raises(model):
    with pytest.raises(ValueError):
        model.recommend([])


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_bad_alpha_raises(model, bad):
    with pytest.raises(ValueError):
        model.recommend(["A1 (2000)"], alpha=bad)


def test_search_and_output_columns(model):
    assert model.search("s1") == ["S1 (2000)"]
    recs = model.recommend(["A1 (2000)"], n=2)
    assert list(recs.columns) == [
        "title", "genres", "score", "content_score", "collab_score", "avg_rating", "n_ratings", "why",
    ]
    assert recs["why"].str.contains("Action").all()


def test_duplicate_titles_made_unique():
    movies = pd.DataFrame(
        {"movieId": [1, 2], "title": ["Same (2005)", "Same (2005)"], "genres": ["Action", "Drama"]}
    )
    ratings = pd.DataFrame({"userId": [1, 1], "movieId": [1, 2], "rating": [4.0, 3.0]})
    m = MovieRecommender(movies, ratings, min_ratings=1)
    assert len(set(m.titles)) == 2


def test_evaluation_runs(data):
    movies, ratings = data
    result = run_evaluation(movies, ratings, n_users=10, n_seeds=2, k=3, min_ratings=10)
    assert {"model", "hit_rate@3", "users_evaluated"} <= set(result.columns)
    assert result["hit_rate@3"].between(0, 1).all()
    assert len(result) == 4
