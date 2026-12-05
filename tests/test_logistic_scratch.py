import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from src.logistic_scratch import LogisticRegressionScratch

def test_matches_sklearn():
    # 1. build the toy data and scale it (same setup as your notebook)
    X, y = make_classification(n_samples=500, n_features=5, n_informative=3,
                           n_redundant=0, random_state=42)
    X = StandardScaler().fit_transform(X) 

    # 2. fit scikit-learn:  ref = LogisticRegression(C=np.inf, max_iter=1000).fit(X, y)
    # 3. fit your class:    model = LogisticRegressionScratch(lr=0.1, n_iters=5000).fit(X, y)
    ref1 = LogisticRegression(C=np.inf, max_iter=1000).fit(X, y)
    ref = LogisticRegressionScratch(lr=0.1, n_iters=5000).fit(X, y)

    assert np.allclose(ref.w, ref1.coef_[0], atol=1e-2)       # slopes
    assert np.allclose(ref.b, ref1.intercept_[0], atol=1e-2)  # intercept
    assert np.allclose(ref.predict_proba(X) , ref1.predict_proba(X)[:, 1] , atol =5e-3 ) # [YOU CODE] one assert for the probabilities//Your measured maximum gap was about 7.5e-4, and your tolerance is 8e-4, which leaves almost no room. A different version of NumPy or scikit-learn could make the test fail for no real reason
    assert np.allclose((ref.predict(X) == ref1.predict(X)).mean() >=0.99 )
    
    # [YOU CODE] one assert for the probabilities
    # [YOU CODE] one assert for the predictions