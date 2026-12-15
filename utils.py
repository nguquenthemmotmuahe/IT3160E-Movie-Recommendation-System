import os
import numpy as np
import pandas as pd

RELEVANT_THRESHOLD = 4.0
KS = (5, 10, 20)
TEST_FRAC = 0.20
VAL_FRAC = 0.15
SEED = 42
RATING_MIN, RATING_MAX = 0.5, 5.0


def load_ratings(data_dir):
    """Read ratings.csv (raw)."""
    return pd.read_csv(os.path.join(data_dir, "ratings.csv"))


def load_split(split_dir):
    """Read the saved split."""
    train = pd.read_csv(os.path.join(split_dir, "train.csv"))
    val = pd.read_csv(os.path.join(split_dir, "val.csv"))
    test = pd.read_csv(os.path.join(split_dir, "test.csv"))
    return train, val, test


NO_GENRES = "(no genres listed)"


def load_clean(data_dir, verbose=False):
    """Read movies.csv and ratings.csv and return (movies, ratings), cleaned.

    Written by M4 to match M1's load_clean() (same call, same columns, same checks),
    because M1's own copy was not uploaded. The raw files on disk are never changed.

    movies : movieId, title (unchanged), genres (unchanged),
             year (the "(YYYY)" at the end of the title, missing if absent),
             genres_list (list split on "|", empty for "(no genres listed)")
    ratings: userId, movieId, rating, timestamp (unchanged), timestamp_utc
    Rows that fail a check are dropped; verbose=True prints what was checked.
    """
    movies = pd.read_csv(os.path.join(data_dir, "movies.csv"))
    ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    n_movies, n_ratings = len(movies), len(ratings)


    bad_movie_id = movies["movieId"].isna() | (movies["movieId"] <= 0)
    dup_movie = movies.duplicated(subset="movieId", keep="first") & ~bad_movie_id
    movies = movies[~(bad_movie_id | dup_movie)].copy()

    bad_ids = (ratings["userId"].isna() | ratings["movieId"].isna()
               | (ratings["userId"] <= 0) | (ratings["movieId"] <= 0))
    unknown_movie = ~ratings["movieId"].isin(movies["movieId"]) & ~bad_ids
    bad_score = ~ratings["rating"].between(RATING_MIN, RATING_MAX) | (ratings["rating"] * 2 % 1 != 0)
    bad_time = ratings["timestamp"].isna() | (ratings["timestamp"] < 0)
    dup_rating = ratings.duplicated(subset=["userId", "movieId"], keep="last")
    checks = {
        "duplicate_movie_rows": int(dup_movie.sum()),
        "duplicate_rating_rows": int(dup_rating.sum()),
        "invalid_movie_ids": int(bad_movie_id.sum()),
        "ratings_with_invalid_ids": int(bad_ids.sum()),
        "ratings_with_unknown_movie": int(unknown_movie.sum()),
        "ratings_with_invalid_score": int(bad_score.sum()),
        "ratings_with_invalid_timestamp": int(bad_time.sum()),
    }
    ratings = ratings[~(bad_ids | unknown_movie | bad_score | bad_time | dup_rating)].copy()


    year = movies["title"].str.strip().str.extract(r"\((\d{4})\)$")[0]
    movies["year"] = pd.to_numeric(year, errors="coerce").astype("Int64")
    movies["genres_list"] = [
        [] if g == NO_GENRES or pd.isna(g) else g.split("|") for g in movies["genres"]
    ]
    ratings["timestamp_utc"] = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)

    movies = movies.reset_index(drop=True)
    ratings = ratings.reset_index(drop=True)
    if verbose:
        print(f"Movies: {n_movies:,} -> {len(movies):,}")
        print(f"Ratings: {n_ratings:,} -> {len(ratings):,}")
        print(checks)
    return movies, ratings


def split(ratings, test_frac=TEST_FRAC, val_frac=VAL_FRAC, out_dir=None):

    df = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)


    n = df.groupby("userId")["movieId"].transform("size")


    pos_from_end = df.groupby("userId").cumcount(ascending=False)


    n_test = np.maximum(1, np.round(n * test_frac)).astype(int)
    n_val = np.maximum(1, np.round(n * val_frac)).astype(int)


    is_test = pos_from_end < n_test
    is_val = (~is_test) & (pos_from_end < n_test + n_val)
    is_train = ~(is_test | is_val)

    train, val, test = df[is_train], df[is_val], df[is_test]
    train, val, test = (x.reset_index(drop=True) for x in (train, val, test))


    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        train.to_csv(os.path.join(out_dir, "train.csv"), index=False)
        val.to_csv(os.path.join(out_dir, "val.csv"), index=False)
        test.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    return train, val, test

def split_report(train, val, test):
    total = len(train) + len(val) + len(test)
    train_users, train_movies = set(train.userId), set(train.movieId)

    report = {
        "rows_train": len(train),
        "rows_val": len(val),
        "rows_test": len(test),
        "share_train": round(len(train) / total, 3),
        "share_val": round(len(val) / total, 3),
        "share_test": round(len(test) / total, 3),
        "users_total": len(set(train.userId) | set(val.userId) | set(test.userId)),
        "users_missing_from_train": len((set(val.userId) | set(test.userId)) - train_users),
        "val_rows_unseen_movie": int((~val.movieId.isin(train_movies)).sum()),
        "test_rows_unseen_movie": int((~test.movieId.isin(train_movies)).sum()),
        "users_time_leak": int(_time_leak_users(train, pd.concat([val, test]))),
    }
    for key, value in report.items():
        print(f"{key:>26}: {value}")
    return report


def _time_leak_users(train, later):
    last_train = train.groupby("userId")["timestamp"].max()
    first_later = later.groupby("userId")["timestamp"].min()
    both = pd.concat([last_train, first_later], axis=1,
                     keys=["last_train", "first_later"]).dropna()
    return (both.last_train > both.first_later).sum()

def evaluate(model, data, train=None, ks=KS, threshold=RELEVANT_THRESHOLD, verbose=True):

    preds = np.array([model.predict(u, m) for u, m in zip(data.userId, data.movieId)],
                     dtype=float)
    preds = np.clip(preds, RATING_MIN, RATING_MAX)
    errors = preds - data.rating.to_numpy()
    results = {
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MAE": float(np.mean(np.abs(errors))),
    }


    relevant = data[data.rating >= threshold].groupby("userId")["movieId"].apply(set)
    seen = train.groupby("userId")["movieId"].apply(set) if train is not None else None

    k_max = max(ks)
    precisions = {k: [] for k in ks}
    recalls = {k: [] for k in ks}
    leaks = 0

    for user, rel in relevant.items():
        recs = list(model.recommend(user, k_max))[:k_max]
        if seen is not None and user in seen.index:
            leaks += len(set(recs) & seen[user])
        for k in ks:
            hits = len(set(recs[:k]) & rel)
            precisions[k].append(hits / k)
            recalls[k].append(hits / len(rel))

    for k in ks:
        results[f"P@{k}"] = float(np.mean(precisions[k])) if precisions[k] else float("nan")
        results[f"R@{k}"] = float(np.mean(recalls[k])) if recalls[k] else float("nan")
    results["users_ranked"] = len(relevant)
    if train is not None:
        results["train_leaks"] = leaks

    if verbose:
        print(type(model).__name__ + " | " + " | ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in results.items()))
    return results

def results_row(model_name, params, results, k=10):
    return (f"{model_name} | {params} | RMSE {results['RMSE']:.4f} | MAE {results['MAE']:.4f} | "
            f"P@{k} {results[f'P@{k}']:.4f} | R@{k} {results[f'R@{k}']:.4f}")


class GlobalMeanModel:
    """Predicts the global mean; recommends the most-rated unseen movies."""
    def fit(self, train):
        self.mu = train.rating.mean()

        counts = train.groupby("movieId").size().reset_index(name="n_ratings")
        counts = counts.sort_values(["n_ratings", "movieId"], ascending=[False, True])
        self.popular = counts["movieId"].tolist()
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()
        return self

    def predict(self, user, movie):
        return self.mu

    def recommend(self, user, k):
        if k <= 0:
            return []
        seen = self.seen.get(user, set())
        out = []
        for m in self.popular:
            if m not in seen:
                out.append(m)
                if len(out) == k:
                    break
        return out

class RandomModel:
    """Random ratings and random unseen movies. Scores should be near the floor."""
    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    def fit(self, train):
        self.movies = train.movieId.unique()
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()
        return self

    def predict(self, user, movie):
        return self.rng.uniform(RATING_MIN, RATING_MAX)

    def recommend(self, user, k):
        seen = self.seen.get(user, set())
        candidates = [m for m in self.movies if m not in seen]
        return list(self.rng.choice(candidates, size=min(k, len(candidates)), replace=False))
