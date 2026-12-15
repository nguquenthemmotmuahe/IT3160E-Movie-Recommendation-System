"""M3: HybridModel - WR for cold-start users, SVD + ItemCF blend for everyone else."""

import numpy as np

from models_m1 import Bias, WeightedRating
from models_m2 import ItemCF, SVDModel
from utils import RATING_MAX, RATING_MIN


class HybridModel:
    """Pick a strategy per user based on how many training ratings they have.

    - Cold start (fewer than `cold_threshold` train ratings, or unknown user):
      WeightedRating (M1), optionally filtered by genre.
    - Otherwise: w_svd * SVD + (1 - w_svd) * ItemCF.

    `pool` is how many candidates each model contributes when recommending.
    """

    def __init__(self, wr, svd, cf, w_svd=0.7, cold_threshold=10, pool=100):
        if not 0.0 <= w_svd <= 1.0:
            raise ValueError("w_svd must be in [0, 1].")
        self.wr, self.svd, self.cf = wr, svd, cf
        self.w_svd = float(w_svd)
        self.cold_threshold = cold_threshold
        self.pool = pool

    @classmethod
    def default(cls, movies, m=10, svd_params=None, cf_params=None, **kwargs):
        """Build a hybrid from M1 + M2 models (pass the tuned parameters)."""
        wr = WeightedRating(movies, m)
        svd = SVDModel(**(svd_params or {}))
        cf = ItemCF(bias=Bias(), **(cf_params or {}))
        return cls(wr, svd, cf, **kwargs)

    def fit(self, train):
        self.wr.fit(train)
        self.svd.fit(train)
        self.cf.fit(train)
        self.n_ratings = train.groupby("userId").size().to_dict()
        return self

    def is_cold(self, user):
        return self.n_ratings.get(user, 0) < self.cold_threshold

    def predict(self, user, movie):
        if self.is_cold(user):
            score = self.wr.predict(user, movie)
        else:
            score = (self.w_svd * self.svd.predict(user, movie)
                     + (1 - self.w_svd) * self.cf.predict(user, movie))
        return float(np.clip(score, RATING_MIN, RATING_MAX))

    def recommend(self, user, k=10):
        if k <= 0:
            return []
        if self.is_cold(user):
            return self.wr.recommend(user, k)

        n = max(self.pool, k)

        candidates = list(dict.fromkeys(
            list(self.svd.recommend(user, n)) + list(self.cf.recommend(user, n))
        ))
        scored = sorted((-self.predict(user, m), m) for m in candidates)
        recs = [m for _, m in scored[:k]]
        for m in self.wr.recommend(user, 2 * k):
            if len(recs) >= k:
                break
            if m not in recs:
                recs.append(m)
        return recs

    def recommend_new_user(self, genres, k=10, *, user=None):
        """Brand-new user picks genres -> top WR movies in those genres."""
        return self.wr.recommend_new_user(genres, k, user=user)

    def explain(self, user, movie):
        """Short reason for the demo."""
        title = self._title(movie)
        if self.is_cold(user):
            return f"{title}: highly rated by many users (weighted rating)."
        cf = self.cf
        u = cf.users.get_indexer([user])[0]
        i = cf.items.get_indexer([movie])[0]
        if u >= 0 and i >= 0:
            rated = cf.R[u]
            sims = cf.S[i, rated.indices].toarray().ravel()
            if sims.sum() > 0:
                liked = np.where(rated.data >= 4.0, sims, 0.0)
                j = int(np.argmax(liked if liked.max() > 0 else sims))
                return (f"{title}: similar to \"{self._title(cf.items[rated.indices[j]])}\", "
                        "which you watched.")
        return f"{title}: matches your taste profile (SVD)."

    def _title(self, movie):
        row = self.wr.movies.loc[self.wr.movies["movieId"] == movie, "title"]
        return str(row.iloc[0]) if len(row) else str(movie)

    def tune_weight(self, val, grid=None):
        """Set w_svd to the grid value with the lowest validation RMSE."""
        grid = np.linspace(0, 1, 11) if grid is None else grid
        warm = val[~val["userId"].map(self.is_cold)]
        s = np.array([self.svd.predict(u, m) for u, m in zip(warm.userId, warm.movieId)])
        c = np.array([self.cf.predict(u, m) for u, m in zip(warm.userId, warm.movieId)])
        y = warm.rating.to_numpy(float)
        rmse = {float(w): float(np.sqrt(np.mean(
            (np.clip(w * s + (1 - w) * c, RATING_MIN, RATING_MAX) - y) ** 2))) for w in grid}
        self.w_svd = min(rmse, key=rmse.get)
        return self.w_svd, rmse
