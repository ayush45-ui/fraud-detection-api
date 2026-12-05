import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class LogisticRegressionScratch:
    """Logistic regression trained with batch gradient descent."""

    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.w = None          # slopes, one per feature
        self.b = None          # intercept
        self.loss_history = []

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)          # the result is saved
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise ValueError("y must be 1-D")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows")

        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            z = X @ self.w + self.b
            y_pred = self._sigmoid(z)

            error = y_pred - y
            dw = (1 / n_samples) * (X.T @ error)
            db = (1 / n_samples) * np.sum(error)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            eps = 1e-15
            y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
            bce = -np.mean(y * np.log(y_pred_clipped) + (1 - y) * np.log(1 - y_pred_clipped))
            self.loss_history.append(bce)

        return self

    def predict_proba(self, X):
        if self.w is None:
            raise RuntimeError("Call fit() before predict_proba()")
        X = np.asarray(X, dtype=float)
        return self._sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

# Toy data: 500 rows, 5 features, fixed seed so results repeat
X, y = make_classification(n_samples=500, n_features=5, n_informative=3,
                           n_redundant=0, random_state=42)
X = StandardScaler().fit_transform(X)   # fine for this toy check; not how we scale the real data


ref = LogisticRegressionScratch(lr=0.1, n_iters = 5000).fit(X, y)
ref_proba = ref.predict_proba(X)[: 1]  # column 1 = probability of class 1
print(ref.w, ref.b)    # the slopes and intercept it learned



# Toy data: 500 rows, 5 features, fixed seed so results repeat
X, y = make_classification(n_samples=500, n_features=5, n_informative=3,
                           n_redundant=0, random_state=42)
X = StandardScaler().fit_transform(X)   # fine for this toy check; not how we scale the real data

# scikit-learn reference. penalty=None means no regularization, like your class
ref1 = LogisticRegression(penalty=None, max_iter=1000).fit(X, y)
ref_proba1 = ref1.predict_proba(X)[:, 1]   # column 1 = probability of class 1
print(ref1.coef_, ref1.intercept_)         # the slopes and intercept it learnt
print(np.abs(ref_proba - ref_proba1).max())