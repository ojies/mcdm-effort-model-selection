"""
From-scratch NumPy implementations of the three ensemble regressors used as
decision alternatives in the ANP-PROMETHEE model-selection framework:

    Bagging   (bootstrap aggregation of CART regression trees)
    Boosting  (gradient boosting with shrinkage)
    Stacking  (heterogeneous base learners + ridge meta-learner, out-of-fold)

No scikit-learn dependency. A single CART regression tree with a vectorised
prefix-sum split finder underlies bagging and boosting; ridge and k-NN serve
as additional stacking base learners.
"""
import numpy as np

# --------------------------------------------------------------------------- #
#  CART regression tree (vectorised SSE-optimal split search)                 #
# --------------------------------------------------------------------------- #
class DecisionTreeRegressor:
    def __init__(self, max_depth=4, min_samples_split=5, max_features=None,
                 rng=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features           # int or None (all)
        self.rng = rng or np.random.default_rng(0)

    def fit(self, X, y):
        self.tree_ = self._build(np.asarray(X, float), np.asarray(y, float), 0)
        return self

    def _build(self, X, y, depth):
        node = {"leaf": True, "value": float(y.mean())}
        if (depth >= self.max_depth or len(y) < self.min_samples_split
                or np.allclose(y, y[0])):
            return node
        feat, thr = self._best_split(X, y)
        if feat is None:
            return node
        left = X[:, feat] <= thr
        if left.all() or (~left).all():
            return node
        node.update(leaf=False, feature=feat, threshold=thr,
                    left=self._build(X[left], y[left], depth + 1),
                    right=self._build(X[~left], y[~left], depth + 1))
        return node

    def _best_split(self, X, y):
        n, d = X.shape
        parent_sse = _sse(y)
        feats = np.arange(d)
        if self.max_features and self.max_features < d:
            feats = self.rng.choice(d, self.max_features, replace=False)
        best_gain, best_feat, best_thr = 1e-12, None, None
        for f in feats:
            order = np.argsort(X[:, f], kind="mergesort")
            xs, ys = X[order, f], y[order]
            csum, csq = np.cumsum(ys), np.cumsum(ys ** 2)
            total, totalsq = csum[-1], csq[-1]
            nl = np.arange(1, n)
            sl, sql = csum[:-1], csq[:-1]
            sr, sqr, nr = total - sl, totalsq - sql, n - np.arange(1, n)
            sse_l = sql - sl ** 2 / nl
            sse_r = sqr - sr ** 2 / nr
            gain = parent_sse - (sse_l + sse_r)
            gain[xs[:-1] == xs[1:]] = -np.inf         # no split on ties
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain = gain[i]
                best_feat = int(f)
                best_thr = 0.5 * (xs[i] + xs[i + 1])
        return best_feat, best_thr

    def predict(self, X):
        X = np.asarray(X, float)
        return np.array([self._one(row, self.tree_) for row in X])

    def _one(self, row, node):
        while not node["leaf"]:
            node = node["left"] if row[node["feature"]] <= node["threshold"] \
                else node["right"]
        return node["value"]


def _sse(y):
    return float(((y - y.mean()) ** 2).sum())


# --------------------------------------------------------------------------- #
#  Ensemble alternatives                                                      #
# --------------------------------------------------------------------------- #
class BaggingRegressor:
    """Bootstrap aggregation of deep CART trees (random-forest style)."""
    def __init__(self, n_estimators=50, max_depth=6, max_features=0.7, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        mf = max(1, int(round(self.max_features * d)))
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for b in range(self.n_estimators):
            idx = rng.integers(0, n, n)                       # bootstrap
            t = DecisionTreeRegressor(self.max_depth, 4, mf,
                                      np.random.default_rng(self.seed + b + 1))
            t.fit(X[idx], y[idx])
            self.trees_.append(t)
        return self

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees_], axis=0)


class GradientBoostingRegressor:
    """Sequential boosting of shallow trees with shrinkage (bias reduction)."""
    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=3, seed=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.f0_ = float(y.mean())
        f = np.full(len(y), self.f0_)
        self.trees_ = []
        rng = np.random.default_rng(self.seed)
        for m in range(self.n_estimators):
            residual = y - f
            t = DecisionTreeRegressor(self.max_depth, 5, None,
                                      np.random.default_rng(self.seed + m + 1))
            t.fit(X, residual)
            f += self.learning_rate * t.predict(X)
            self.trees_.append(t)
        return self

    def predict(self, X):
        pred = np.full(len(X), self.f0_)
        for t in self.trees_:
            pred += self.learning_rate * t.predict(X)
        return pred


class RidgeRegressor:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = (X - self.mu_) / self.sd_
        A = np.column_stack([np.ones(len(Z)), Z])
        G = A.T @ A + self.alpha * np.eye(A.shape[1])
        self.beta_ = np.linalg.solve(G, A.T @ y)
        return self

    def predict(self, X):
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return self.beta_[0] + Z @ self.beta_[1:]


class KNNRegressor:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.Z_ = (X - self.mu_) / self.sd_
        self.y_ = np.asarray(y, float)
        return self

    def predict(self, X):
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        out = np.empty(len(Z))
        for i, z in enumerate(Z):
            d = np.sqrt(((self.Z_ - z) ** 2).sum(1))
            out[i] = self.y_[np.argsort(d)[:self.k]].mean()
        return out


class StackingRegressor:
    """Out-of-fold stacking: heterogeneous base learners + ridge meta-model."""
    def __init__(self, n_folds=5, seed=0):
        self.n_folds = n_folds
        self.seed = seed

    def _bases(self):
        return [BaggingRegressor(40, 6, 0.7, self.seed),
                GradientBoostingRegressor(150, 0.05, 3, self.seed),
                KNNRegressor(3),
                RidgeRegressor(1.0)]

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n = len(y)
        rng = np.random.default_rng(self.seed)
        folds = np.array_split(rng.permutation(n), self.n_folds)
        bases = self._bases()
        meta_X = np.zeros((n, len(bases)))
        for j, base in enumerate(bases):                     # out-of-fold preds
            for te in folds:
                tr = np.setdiff1d(np.arange(n), te)
                b = _clone(base).fit(X[tr], y[tr])
                meta_X[te, j] = b.predict(X[te])
        self.meta_ = RidgeRegressor(0.5).fit(meta_X, y)
        self.bases_ = [_clone(b).fit(X, y) for b in bases]   # refit on full data
        return self

    def predict(self, X):
        meta_X = np.column_stack([b.predict(X) for b in self.bases_])
        return self.meta_.predict(meta_X)


def _clone(m):
    import copy
    return copy.deepcopy(m)


MODELS = {
    "Bagging":  lambda seed=0: BaggingRegressor(50, 6, 0.7, seed),
    "Boosting": lambda seed=0: GradientBoostingRegressor(200, 0.05, 3, seed),
    "Stacking": lambda seed=0: StackingRegressor(5, seed),
}
