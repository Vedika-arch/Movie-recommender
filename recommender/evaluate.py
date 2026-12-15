"""Offline evaluation: leave-one-out Hit Rate@K.

For each sampled user we take the movies they LIKED (rating >= 4), in time order:
  - the last liked movie is hidden (the 'target')
  - the 5 liked movies before it are the 'seeds' we feed to the recommender
We then check whether the target appears in the top-K recommendations.
The hidden rating is removed from the training data, so there is no leakage.

Run:  python -m recommender.evaluate --data-dir data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import MovieRecommender

CONFIGS = {"Content-only": 0.0, "Collaborative-only": 1.0, "Hybrid (alpha=0.5)": 0.5}


def run_evaluation(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tags: pd.DataFrame | None = None,
    n_users: int = 300,
    n_seeds: int = 5,
    k: int = 10,
    like_threshold: float = 4.0,
    min_ratings: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    counts = ratings.groupby("movieId").size()
    # +1 because the held-out rating is removed from training
    eligible = set(counts[counts >= min_ratings + 1].index)

    liked = ratings[(ratings["rating"] >= like_threshold) & ratings["movieId"].isin(eligible)]
    liked = liked.sort_values(["userId", "timestamp", "movieId"])
    per_user = {u: g for u, g in liked.groupby("userId") if len(g) >= n_seeds + 1}
    if not per_user:
        raise ValueError("No user has enough liked movies for evaluation.")

    rng = np.random.default_rng(seed)
    users = sorted(per_user)
    if len(users) > n_users:
        users = sorted(rng.choice(users, size=n_users, replace=False).tolist())

    held_rows = {u: per_user[u].iloc[-1] for u in users}
    seed_ids = {u: per_user[u]["movieId"].iloc[-(n_seeds + 1):-1].tolist() for u in users}

    # training data = all ratings except the held-out (user, movie) pairs
    held_pairs = pd.MultiIndex.from_tuples([(u, int(r["movieId"])) for u, r in held_rows.items()])
    train_pairs = pd.MultiIndex.from_frame(ratings[["userId", "movieId"]])
    train = ratings[~train_pairs.isin(held_pairs)]

    model = MovieRecommender(movies, train, tags, min_ratings=min_ratings)
    seen_by_user = train.groupby("userId")["movieId"].apply(list).to_dict()
    popular_order = model.movies.sort_values("n_ratings", ascending=False)["movieId"].tolist()

    hits = {name: 0 for name in CONFIGS}
    hits["Popularity baseline"] = 0

    for u in users:
        target_id = int(held_rows[u]["movieId"])
        seed_titles = [model.id_to_title[m] for m in seed_ids[u] if m in model.id_to_title]
        seen_ids = set(seen_by_user.get(u, []))
        exclude = [model.id_to_title[m] for m in seen_ids if m in model.id_to_title]
        target_title = model.id_to_title[target_id]

        for name, alpha in CONFIGS.items():
            recs = model.recommend(seed_titles, n=k, alpha=alpha, exclude=exclude)
            hits[name] += int(target_title in set(recs["title"]))

        top = [m for m in popular_order if m not in seen_ids][:k]
        hits["Popularity baseline"] += int(target_id in top)

    result = pd.DataFrame(
        {
            "model": list(hits),
            f"hit_rate@{k}": [round(h / len(users), 4) for h in hits.values()],
            "users_evaluated": len(users),
        }
    )
    return result.sort_values(f"hit_rate@{k}", ascending=False).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Leave-one-out Hit Rate@K evaluation")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--users", type=int, default=300)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args()

    d = Path(args.data_dir)
    movies = pd.read_csv(d / "movies.csv")
    ratings = pd.read_csv(d / "ratings.csv")
    tags = pd.read_csv(d / "tags.csv") if (d / "tags.csv").exists() else None
    print(run_evaluation(movies, ratings, tags, n_users=args.users, n_seeds=args.seeds, k=args.k).to_string(index=False))


if __name__ == "__main__":
    main()
