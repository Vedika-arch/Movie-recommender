"""Hybrid movie recommender.

Two signals are combined:

1. Content-based: TF-IDF vectors built from genres + user tags, compared with cosine similarity.
2. Item-based collaborative filtering: each movie is a vector of (mean-centred) user ratings;
   movies liked by the same people end up close together.

final_score = alpha * collaborative + (1 - alpha) * content
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NO_GENRES = "(no genres listed)"


def split_genres(genres) -> list[str]:
    """'Action|Sci-Fi' -> ['Action', 'Sci-Fi']; missing / '(no genres listed)' -> []."""
    if not isinstance(genres, str) or genres == NO_GENRES:
        return []
    return [g for g in genres.split("|") if g]


class MovieRecommender:
    def __init__(
        self,
        movies: pd.DataFrame,
        ratings: pd.DataFrame,
        tags: pd.DataFrame | None = None,
        alpha: float = 0.5,
        min_ratings: int = 10,
        shrinkage: float = 20.0,
    ):
        """
        movies:  columns movieId, title, genres
        ratings: columns userId, movieId, rating
        tags:    optional, columns movieId, tag
        alpha:   weight of the collaborative score (0 = content only, 1 = collaborative only)
        min_ratings: movies with fewer ratings are never recommended (their stats are too noisy)
        shrinkage:   damps collaborative similarity for movies with few ratings
        """
        self._check_alpha(alpha)
        self.alpha = alpha
        self.min_ratings = min_ratings

        movies = movies.drop_duplicates("movieId").reset_index(drop=True).copy()
        # Make titles unique so a title always identifies exactly one movie.
        dup = movies["title"].duplicated(keep=False)
        movies.loc[dup, "title"] = movies.loc[dup, "title"] + " [id " + movies.loc[dup, "movieId"].astype(str) + "]"

        # --- rating statistics per movie ---
        stats = ratings.groupby("movieId")["rating"].agg(avg_rating="mean", n_ratings="count")
        movies = movies.merge(stats, on="movieId", how="left")
        movies["avg_rating"] = movies["avg_rating"].fillna(0.0)
        movies["n_ratings"] = movies["n_ratings"].fillna(0).astype(int)
        movies["genre_list"] = movies["genres"].apply(split_genres)
        self.movies = movies

        self._title_to_idx = {t: i for i, t in enumerate(movies["title"])}
        self._lower_to_title = {t.lower(): t for t in movies["title"]}
        self._id_to_idx = {mid: i for i, mid in enumerate(movies["movieId"])}
        self.id_to_title = dict(zip(movies["movieId"], movies["title"]))

        # --- content features ---
        self._tfidf = self._build_content_matrix(tags)

        # --- collaborative features ---
        self._item_user = self._build_item_user_matrix(ratings)
        n = movies["n_ratings"].to_numpy(dtype=float)
        self._damp = n / (n + shrinkage)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_dir(cls, data_dir: str | Path, **kwargs) -> "MovieRecommender":
        data_dir = Path(data_dir)
        for name in ("movies.csv", "ratings.csv"):
            if not (data_dir / name).exists():
                raise FileNotFoundError(
                    f"{data_dir / name} not found. Download MovieLens 'ml-latest-small' "
                    "and copy movies.csv, ratings.csv, tags.csv into the data/ folder."
                )
        movies = pd.read_csv(data_dir / "movies.csv")
        ratings = pd.read_csv(data_dir / "ratings.csv")
        tags_path = data_dir / "tags.csv"
        tags = pd.read_csv(tags_path) if tags_path.exists() else None
        return cls(movies, ratings, tags, **kwargs)

    def _build_content_matrix(self, tags: pd.DataFrame | None):
        if tags is not None and len(tags):
            tag_text = (
                tags.assign(tag=tags["tag"].astype(str).str.lower())
                .groupby("movieId")["tag"]
                .apply(" ".join)
            )
            tag_col = self.movies["movieId"].map(tag_text).fillna("")
        else:
            tag_col = pd.Series("", index=self.movies.index)

        # 'Sci-Fi' -> 'scifi' so each genre stays a single token.
        genre_col = self.movies["genre_list"].apply(lambda gs: " ".join(g.lower().replace("-", "") for g in gs))
        soup = (genre_col + " " + tag_col).str.strip()
        vectorizer = TfidfVectorizer(stop_words="english")
        return vectorizer.fit_transform(soup)

    def _build_item_user_matrix(self, ratings: pd.DataFrame) -> csr_matrix:
        r = ratings[["userId", "movieId", "rating"]].copy()
        r = r[r["movieId"].isin(self._id_to_idx)]
        # Mean-centre per user so 'harsh' and 'generous' raters become comparable.
        r["rating"] = r["rating"] - r.groupby("userId")["rating"].transform("mean")
        rows = r["movieId"].map(self._id_to_idx).to_numpy()
        cols, uniques = pd.factorize(r["userId"])
        return csr_matrix(
            (r["rating"].to_numpy(dtype=float), (rows, cols)),
            shape=(len(self.movies), len(uniques)),
        )

    # ------------------------------------------------------------------ lookup helpers
    @property
    def titles(self) -> list[str]:
        return self.movies["title"].tolist()

    def search(self, query: str, limit: int = 10) -> list[str]:
        """Case-insensitive substring search, most-rated movies first."""
        hit = self.movies[self.movies["title"].str.contains(query, case=False, regex=False)]
        return hit.sort_values("n_ratings", ascending=False)["title"].head(limit).tolist()

    def index_of(self, title: str) -> int:
        if title in self._title_to_idx:
            return self._title_to_idx[title]
        canonical = self._lower_to_title.get(str(title).lower())
        if canonical is not None:
            return self._title_to_idx[canonical]
        suggestions = self.search(str(title), limit=5)
        hint = f" Did you mean: {suggestions}?" if suggestions else ""
        raise KeyError(f"Movie not found: {title!r}.{hint}")

    # ------------------------------------------------------------------ recommendation
    @staticmethod
    def _check_alpha(alpha: float) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")

    @staticmethod
    def _aggregate(sim: np.ndarray, how: str) -> np.ndarray:
        """Collapse a (k watched x n movies) similarity grid into one score per movie."""
        if how == "max":
            return sim.max(axis=0)
        if how == "blend":
            return 0.5 * sim.mean(axis=0) + 0.5 * sim.max(axis=0)
        return sim.mean(axis=0)

    def recommend(
        self,
        titles: list[str],
        n: int = 10,
        alpha: float | None = None,
        exclude: list[str] | None = None,
        aggregate: str = "mean",
    ) -> pd.DataFrame:
        """Recommend `n` movies similar to the watched `titles`.

        exclude:   extra titles that must not be recommended (e.g. everything the user has seen).
        aggregate: how similarities to the watched movies are combined.
                   "mean" = average over all watched movies (favours the dominant taste),
                   "max"  = closeness to the single nearest watched movie (every pick gets a say),
                   "blend" = half of each.
        """
        alpha = self.alpha if alpha is None else alpha
        self._check_alpha(alpha)
        if n < 1:
            raise ValueError("n must be at least 1")
        if aggregate not in ("mean", "max", "blend"):
            raise ValueError("aggregate must be 'mean', 'max' or 'blend'")
        titles = list(titles)
        if not titles:
            raise ValueError("Provide at least one watched movie.")

        watched = [self.index_of(t) for t in titles]

        # similarity of every movie to each watched movie, then averaged over the watched list
        content = self._aggregate(cosine_similarity(self._tfidf[watched], self._tfidf), aggregate)
        collab = cosine_similarity(self._item_user[watched], self._item_user)
        collab = self._aggregate(np.clip(collab, 0, None), aggregate) * self._damp
        score = alpha * collab + (1 - alpha) * content

        allowed = self.movies["n_ratings"].to_numpy() >= self.min_ratings
        blocked = set(watched) | {self.index_of(t) for t in (exclude or [])}
        allowed[list(blocked)] = False

        masked = np.where(allowed, score, -np.inf)
        order = [i for i in np.argsort(-masked, kind="stable")[:n] if np.isfinite(masked[i])]

        watched_genres = set().union(*(self.movies.at[i, "genre_list"] for i in watched))
        rows = []
        for i in order:
            m = self.movies.iloc[i]
            shared = [g for g in m["genre_list"] if g in watched_genres]
            reasons = []
            if shared:
                reasons.append("Shares genres: " + ", ".join(shared))
            if collab[i] >= 0.1:
                reasons.append("Fans of your picks also liked it")
            rows.append(
                {
                    "title": m["title"],
                    "genres": m["genres"],
                    "score": round(float(score[i]), 3),
                    "content_score": round(float(content[i]), 3),
                    "collab_score": round(float(collab[i]), 3),
                    "avg_rating": round(float(m["avg_rating"]), 2),
                    "n_ratings": int(m["n_ratings"]),
                    "why": "; ".join(reasons) or "Similar overall profile",
                }
            )
        columns = ["title", "genres", "score", "content_score", "collab_score", "avg_rating", "n_ratings", "why"]
        return pd.DataFrame(rows, columns=columns)
