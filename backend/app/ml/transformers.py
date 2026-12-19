"""Small sklearn transformers for the approved plans. Module level, so fitted pipelines pickle."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip to [Q1 - k*IQR, Q3 + k*IQR]; the fences are learned on the training data only."""

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(values, 25, axis=0), np.nanpercentile(values, 75, axis=0)
        iqr = q3 - q1
        self.lower_, self.upper_ = q1 - self.k * iqr, q3 + self.k * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class SignedLog1p(BaseEstimator, TransformerMixin):
    """log(1 + x), sign-preserving, so an unexpected negative value in new data cannot become NaN."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.sign(values) * np.log1p(np.abs(values))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Category -> its share in the training data; unseen categories -> 0."""

    def fit(self, X, y=None):
        frame = _frame(X)
        self.columns_ = list(frame.columns)
        self.maps_ = [frame[c].astype(str).value_counts(normalize=True).to_dict() for c in frame.columns]
        return self

    def transform(self, X):
        frame = _frame(X)
        out = [frame[c].astype(str).map(m).fillna(0.0).to_numpy(dtype=float) for c, m in zip(frame.columns, self.maps_)]
        return np.column_stack(out)

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.columns_
        return np.asarray([f"{n}_freq" for n in names], dtype=object)


class BinaryEncoder(BaseEstimator, TransformerMixin):
    """Category id (learned on train, unseen -> 0) written as bits: log2(k) columns instead of k."""

    def fit(self, X, y=None):
        frame = _frame(X)
        self.columns_ = list(frame.columns)
        self.codes_, self.bits_ = [], []
        for c in frame.columns:
            categories = sorted(frame[c].astype(str).unique())
            self.codes_.append({v: i + 1 for i, v in enumerate(categories)})  # 0 = unseen
            self.bits_.append(max(1, int(np.ceil(np.log2(len(categories) + 1)))))
        return self

    def transform(self, X):
        frame = _frame(X)
        out = []
        for c, codes, bits in zip(frame.columns, self.codes_, self.bits_):
            ids = frame[c].astype(str).map(codes).fillna(0).to_numpy(dtype=np.int64)
            out.append(((ids[:, None] >> np.arange(bits)) & 1).astype(float))
        return np.hstack(out)

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.columns_
        return np.asarray([f"{n}_bit{b}" for n, bits in zip(names, self.bits_) for b in range(bits)], dtype=object)
