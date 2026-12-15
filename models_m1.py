"""M1 baselines and genre-based cold-start recommendations."""

import numpy as np
import pandas as pd

from utils import GlobalMeanModel, RATING_MAX, RATING_MIN


class WeightedRating:
    """Rank films by their training mean shrunk toward the global mean."""

    def __init__(self, movies, m):
        self.movies = movies
        self.m = float(m)
        if not np.isfinite(self.m) or self.m < 0:
            raise ValueError("m must be finite and non-negative.")

    def fit(self, train):
        if train.empty:
            raise ValueError("WeightedRating.fit requires at least one training rating.")

        self.mu = float(train["rating"].mean())
        counts = train.groupby("movieId")["rating"].agg(v="size", R="mean")
        counts["WR"] = (counts["v"] * counts["R"] + self.m * self.mu) / (
            counts["v"] + self.m
        )
        self.ranking = counts.reset_index().sort_values(
            ["WR", "v", "movieId"], ascending=[False, False, True]
        ).reset_index(drop=True)
        self.ranking = self.ranking.merge(
            self.movies[["movieId", "title", "year", "genres", "genres_list"]],
            on="movieId",
            how="left",
            sort=False,
            validate="one_to_one",
        )
        self.scores = counts["WR"].to_dict()
        self.ranked_ids = self.ranking["movieId"].tolist()
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()

        genre_rows = self.ranking[["movieId", "genres_list"]].explode("genres_list")
        genre_rows = genre_rows.dropna(subset=["genres_list"]).copy()
        genre_rows["genre_key"] = genre_rows["genres_list"].str.casefold()
        self.by_genre = genre_rows.groupby("genre_key")["movieId"].apply(set).to_dict()
        self.genre_names = sorted(
            {genre for genres in self.movies["genres_list"] for genre in genres}
        )
        return self

    def predict(self, user, movie):
        return self.scores.get(movie, self.mu)

    def recommend(self, user, k=10):
        if k <= 0:
            return []
        seen = self.seen.get(user, set())
        return [movie for movie in self.ranked_ids if movie not in seen][:k]

    def recommend_new_user(self, genres, k=10, *, user=None):
        """Return up to k IDs matching any requested genre in WR order.

        An empty selection uses the overall ranking. Pass a user ID to exclude
        movies that a user with a short training history already rated.
        """
        if k <= 0:
            return []
        if genres is None:
            genres = ()
        elif isinstance(genres, str):
            genres = (genres,)
        keys = {genre.strip().casefold() for genre in genres if genre.strip()}
        if not keys:
            return self.recommend(user, k)

        known_keys = {genre.casefold() for genre in self.genre_names}
        unknown = sorted(keys - known_keys)
        if unknown:
            raise ValueError("Unknown genres: " + ", ".join(unknown))
        matching = set().union(*(self.by_genre.get(key, ()) for key in keys))
        seen = self.seen.get(user, set())
        return [
            movie for movie in self.ranked_ids if movie in matching and movie not in seen
        ][:k]


def recommend_new_user(genres, k, *, model, user=None):
    """Call the genre fallback with the caller's fitted WeightedRating model."""
    return model.recommend_new_user(genres, k, user=user)


class Bias:
    """Predict ratings as global mean + user bias + movie bias."""

    def __init__(self, reg_user=10.0, reg_movie=10.0, n_iter=10):
        self.reg_user = reg_user
        self.reg_movie = reg_movie
        self.n_iter = n_iter

    def fit(self, train):
        if train.empty:
            raise ValueError("Bias.fit requires at least one training rating.")

        self.users = pd.Index(np.sort(train["userId"].unique()))
        self.movies = pd.Index(np.sort(train["movieId"].unique()))
        user_idx = self.users.get_indexer(train["userId"])
        movie_idx = self.movies.get_indexer(train["movieId"])
        ratings = train["rating"].to_numpy(dtype=float)
        self.mu = float(ratings.mean())
        residual = ratings - self.mu

        user_counts = np.bincount(user_idx)
        movie_counts = np.bincount(movie_idx)
        movie_bias = np.zeros(len(self.movies))
        user_bias = np.zeros(len(self.users))
        for _ in range(self.n_iter):
            user_bias = np.bincount(
                user_idx, weights=residual - movie_bias[movie_idx]
            ) / (user_counts + self.reg_user)
            movie_bias = np.bincount(
                movie_idx, weights=residual - user_bias[user_idx]
            ) / (movie_counts + self.reg_movie)

        self.user_bias = dict(zip(self.users, user_bias.tolist()))
        self.movie_bias = dict(zip(self.movies, movie_bias.tolist()))
        self.movie_bias_values = movie_bias
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()
        return self

    def predict(self, user, movie):
        score = self.mu + self.user_bias.get(user, 0.0) + self.movie_bias.get(movie, 0.0)
        return min(RATING_MAX, max(RATING_MIN, score))

    def recommend(self, user, k=10):
        scores = self.mu + self.user_bias.get(user, 0.0) + self.movie_bias_values
        scores = np.clip(scores, RATING_MIN, RATING_MAX)
        order = np.argsort(-scores, kind="stable")
        seen = self.seen.get(user, set())
        unseen = [movie for movie in self.movies[order].tolist() if movie not in seen]
        return unseen[:max(0, k)]
