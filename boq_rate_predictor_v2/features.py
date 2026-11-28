"""Turning BOQ items into numbers a model can learn from.

Three kinds of features, in plain terms:

- The words in the description, as TF-IDF weights. "Grade 40" and
  "columns" each push the rate in their own direction, and common
  words like "in" and "to" count for almost nothing.
- The unit, one-hot encoded. A rate per m3 and a rate per kg live on
  very different scales, so the model needs to know which one it is.
- The quantity, as log1p then standardised. Doubling a quantity does
  not double a rate, so the log keeps big quantities from dominating.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_MAX_FEATURES = 64


class FeatureBuilder:
    """Fit-once feature builder shared by every model in this repo."""

    def __init__(self, max_features=DEFAULT_MAX_FEATURES):
        self.max_features = max_features
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.unit_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.quantity_scaler = StandardScaler()
        self.n_features = None

    def fit(self, rows):
        """Learn the vocabulary, units and quantity scale from rows."""
        self.tfidf.fit([row["description"] for row in rows])
        self.unit_encoder.fit([[row["unit"]] for row in rows])
        quantities = np.log1p([row["quantity"] for row in rows]).reshape(-1, 1)
        self.quantity_scaler.fit(quantities)
        self.n_features = self.transform(rows).shape[1]
        return self

    def transform(self, rows):
        """Turn rows into a dense feature matrix."""
        text = self.tfidf.transform([row["description"] for row in rows]).toarray()
        units = self.unit_encoder.transform([[row["unit"]] for row in rows])
        quantities = np.log1p([row["quantity"] for row in rows]).reshape(-1, 1)
        quantities = self.quantity_scaler.transform(quantities)
        return np.hstack([text, units, quantities])

    def fit_transform(self, rows):
        """Fit on rows and return their feature matrix."""
        self.fit(rows)
        return self.transform(rows)


def build_features(rows, max_features=DEFAULT_MAX_FEATURES):
    """Build a fitted FeatureBuilder and the feature matrix for rows."""
    builder = FeatureBuilder(max_features=max_features)
    matrix = builder.fit_transform(rows)
    return builder, matrix
