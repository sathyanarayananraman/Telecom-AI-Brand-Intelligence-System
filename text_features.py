import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class VaderFeatures(BaseEstimator, TransformerMixin):
    """Turns raw text into 4 dense VADER scores: compound, pos, neg, neu."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        an = SentimentIntensityAnalyzer()
        rows = []
        for t in X:
            s = an.polarity_scores(str(t))
            rows.append([s["compound"], s["pos"], s["neg"], s["neu"]])
        return sparse.csr_matrix(np.asarray(rows, dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.array(["vader_compound", "vader_pos", "vader_neg", "vader_neu"])
