import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.exception import OysterPipelineError
from src.utils import FEATURE_COLUMNS


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
IN_PARENTHESES = re.compile(r"\((-?\d+(?:\.\d+)?)\)")


def parse_length(value: object) -> float:
    """Use the parenthesized measurement when present, matching the EDA notebook."""
    if pd.isna(value):
        return np.nan
    text = str(value)
    parenthesized = IN_PARENTHESES.search(text)
    if parenthesized:
        return float(parenthesized.group(1))
    first = NUMBER.search(text)
    return float(first.group(0)) if first else np.nan


class FeatureParser(BaseEstimator, TransformerMixin):
    """Convert raw oyster measurements to the four numeric model features."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "FeatureParser":
        self._validate(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate(X)
        result = X.loc[:, list(FEATURE_COLUMNS)].copy()
        result["Length(cm)"] = result["Length(cm)"].map(parse_length)
        for column in FEATURE_COLUMNS:
            result[column] = pd.to_numeric(result[column], errors="coerce")
        return result

    @staticmethod
    def _validate(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise OysterPipelineError("Input must be a pandas DataFrame.")
        missing = set(FEATURE_COLUMNS) - set(X.columns)
        if missing:
            raise OysterPipelineError(f"Missing feature columns: {sorted(missing)}")


def make_preprocessor(scale: bool) -> Pipeline:
    steps = [
        ("parse", FeatureParser()),
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)
