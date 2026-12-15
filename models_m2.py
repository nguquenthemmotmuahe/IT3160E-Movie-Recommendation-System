"""M2: binary cosine CF (ranking) and biased matrix factorization (rating)."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

class ItemCF:
    """Positive-feedback cosine ranking; auxiliary rating head for M3/M4."""
    def __init__(self, k=200, min_ratings=1, min_common=3, bias=None, shrinkage=2.0, feedback='positive'):
        if min(k, min_ratings, min_common) < 1 or shrinkage < 0:
            raise ValueError('Invalid CF parameters')
        from models_m1 import Bias
        self.bias = Bias() if bias is None else bias
        self.shrinkage, self.min_ratings, self.k = shrinkage, min_ratings, k
        self.feedback = feedback
        self.min_common = min_common

    def fit(self, train):
        self.users, self.items, self.R, u, i, r = rating_matrix(train)
        self.movies = self.items
        if self.feedback == 'positive':
            values = (r >= 4).astype(float)
        elif self.feedback == 'observed':
            values = np.ones(len(train))
        else:
            raise ValueError('feedback must be positive or observed')
        X = csr_matrix((values, (u, i)), shape=(len(self.users), len(self.movies)))
        X.eliminate_zeros()
        self.X = X
        self.user_index = dict(zip(self.users, range(len(self.users))))
        self.item_index = dict(zip(self.items, range(len(self.items))))
        self.bias.fit(train)
        base = np.array([self.bias.predict(a, b) for a, b in zip(train.userId, train.movieId)])
        self.residual = csr_matrix((r - base, (u, i)), shape=X.shape)
        self.seen = train.groupby('userId').movieId.apply(set).to_dict()
        self.popular = self.items[np.argsort(-np.bincount(i), kind='stable')].tolist()
        counts = np.asarray(X.sum(axis=0)).ravel()
        norms = np.sqrt(counts)
        rows, cols, weights = [], [], []

        for start in range(0, len(self.movies), 128):
            ids = np.arange(start, min(start + 128, len(self.movies)))
            common = (X[:, ids].T @ X).toarray()
            denom = norms[ids, None] * norms[None, :]
            sim = np.divide(common, denom, out=np.zeros_like(common), where=denom > 0)
            sim[common < self.min_common] = 0
            sim[:, counts < self.min_ratings] = 0
            sim[counts[ids] < self.min_ratings, :] = 0
            for row, movie in enumerate(ids):
                sim[row, movie] = 0
                candidates = np.flatnonzero(sim[row] > 0)
                top = candidates[np.argsort(-sim[row, candidates], kind='stable')[:self.k]]
                rows.extend([movie] * len(top))
                cols.extend(top)
                weights.extend(sim[row, top])
        self.S = csr_matrix((weights, (rows, cols)), shape=(len(self.movies), len(self.movies)))
        return self

    def predict(self, user, movie):
        """Auxiliary rating head: Bias + shrunk rating residual, not rank score."""
        base = self.bias.predict(user, movie)
        u, i = self.user_index.get(user, -1), self.item_index.get(movie, -1)
        if u >= 0 and i >= 0:
            rated = self.R[u]
            weights = self.S[i, rated.indices].toarray().ravel()
            total = weights.sum()
            if total > 0:
                residual = self.residual[u, rated.indices].toarray().ravel()
                base += weights @ residual / (total + self.shrinkage)
        return float(np.clip(base, .5, 5))

    def rank_scores(self, user):

        u = self.user_index.get(user, -1)
        if u < 0:
            return np.zeros(len(self.movies))
        return np.asarray(self.S @ self.X[u].toarray().ravel()).ravel()

    def recommend(self, user, k=10):
        if k <= 0:
            return []
        seen = self.seen.get(user, set())
        scores = self.rank_scores(user)
        if seen:
            scores[self.movies.get_indexer(list(seen))] = -np.inf
        order = np.argsort(-scores, kind='stable')
        out = self.movies[order[scores[order] > 0][:k]].tolist()
        excluded = seen | set(out)
        out += [m for m in self.popular if m not in excluded][:k-len(out)]
        return out


def rating_matrix(train):

    if train.empty or train.duplicated(["userId", "movieId"]).any():
        raise ValueError("Train must have unique user/movie pairs and be nonempty.")
    users = pd.Index(sorted(train.userId.unique()))
    movies = pd.Index(sorted(train.movieId.unique()))
    u = users.get_indexer(train.userId)
    i = movies.get_indexer(train.movieId)
    r = train.rating.to_numpy(float)
    if not np.isfinite(r).all() or not ((r >= .5) & (r <= 5)).all():
        raise ValueError("Ratings must be finite and in [0.5, 5].")
    R = csr_matrix((r, (u, i)), shape=(len(users), len(movies)))
    return users, movies, R, u, i, r


def sgd_epoch(P, Q, bu, bi, mu, u, i, r, order, lr, reg):
    for j in order:
        a, b = u[j], i[j]
        p, q = P[a].copy(), Q[b].copy()
        prediction = mu + bu[a] + bi[b] + p @ q
        error = r[j] - prediction

        bu[a] += lr * (error - reg * bu[a])
        bi[b] += lr * (error - reg * bi[b])
        P[a] += lr * (error * q - reg * p)
        Q[b] += lr * (error * p - reg * q)



try:
    from numba import njit
    _sgd_epoch = njit(sgd_epoch)
except ImportError:
    _sgd_epoch = sgd_epoch


class SVDModel:
    """Biased matrix factorization trained by SGD on observed ratings."""
    def __init__(self, factors=40, lr=.01, reg=.05, epochs=20, seed=42):
        if factors < 1 or lr <= 0 or reg < 0 or epochs < 1:
            raise ValueError("Invalid SVD parameters")
        self.factors = factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.seed = seed

    def fit(self, train):
        self.users, self.items, self.R, u, i, r = rating_matrix(train)
        self.mu = r.mean()
        self.user_index = dict(zip(self.users, range(len(self.users))))
        self.item_index = dict(zip(self.items, range(len(self.items))))
        rng = np.random.default_rng(self.seed)
        self.P = rng.normal(0, .1, (len(self.users), self.factors))
        self.Q = rng.normal(0, .1, (len(self.items), self.factors))
        self.bu = np.zeros(len(self.users))
        self.bi = np.zeros(len(self.items))
        self.history = []
        for epoch in range(self.epochs):
            _sgd_epoch(self.P, self.Q, self.bu, self.bi, self.mu, u, i, r,
                       rng.permutation(len(r)), self.lr, self.reg)
            pred = self.mu + self.bu[u] + self.bi[i] + (self.P[u] * self.Q[i]).sum(axis=1)
            self.history.append(float(np.sqrt(np.mean((r - pred) ** 2))))
        return self

    def predict(self, user, movie):
        u = self.user_index.get(user, -1)
        i = self.item_index.get(movie, -1)
        score = self.mu
        if u >= 0:
            score += self.bu[u]
        if i >= 0:
            score += self.bi[i]
        if u >= 0 and i >= 0:
            score += self.P[u] @ self.Q[i]
        return float(np.clip(score, .5, 5))

    def recommend(self, user, k=10):
        u = self.user_index.get(user, -1)
        scores = self.mu + self.bi
        if u >= 0:
            scores += self.bu[u] + self.Q @ self.P[u]
        scores = np.clip(scores, .5, 5)
        if u >= 0:
            scores[self.R[u].indices] = -np.inf
        order = np.argsort(-scores, kind='stable')
        return self.items[order[np.isfinite(scores[order])][:k]].tolist()


FunkSVD = SVDModel
ImplicitItemCF = ItemCF
