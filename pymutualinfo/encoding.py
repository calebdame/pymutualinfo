"""Utilities for encoding categorical features."""

from typing import Dict, Tuple
import pandas as pd
import numpy as np

from ._inputs import _is_plain, needs_encoding, to_matrix
from ._polars import as_pandas


def encode_frame(
    features: pd.DataFrame | np.ndarray, method: str = "label"
) -> Tuple[pd.DataFrame, Dict[str, "LabelEncoder | Dict[str, float]"]]:
    """Copy of *features* with its categorical columns encoded, and the encoders."""
    # scikit-learn is imported lazily: importing it costs about 0.3 s, which
    # every worker process of a parallel run would otherwise pay.
    from sklearn.preprocessing import LabelEncoder

    encoders: Dict[str, "LabelEncoder | Dict[str, float]"] = {}

    if isinstance(features, np.ndarray):
        features = pd.DataFrame(features)

    if not isinstance(features, pd.DataFrame):
        raise ValueError("features must be a pandas or polars DataFrame or a NumPy array")

    # Numeric columns stored as ``object`` (e.g. from a mixed-type ndarray) are not
    # encoded. By position, not by name: column names may repeat.
    columns = []
    for j, name in enumerate(features.columns):
        column = features.iloc[:, j]
        if needs_encoding(column):
            # Older pandas versions turn missing entries into the text "nan" or
            # "None"; keep them missing so every version and library agrees.
            text = column.astype(str).where(column.notna(), np.nan)
            if method == "label":
                encoder = LabelEncoder()
                codes = encoder.fit_transform(text)
            elif method == "frequency":
                encoder = text.value_counts(normalize=True).to_dict()
                codes = text.map(encoder).to_numpy()
            else:
                raise ValueError("method must be 'label' or 'frequency'")
            encoders[name] = encoder
            column = pd.Series(codes, index=features.index)
        columns.append(column)
    if encoders:
        names = features.columns
        features = pd.concat(columns, axis=1)
        features.columns = names
    return features, encoders


def encode_features(
    features: pd.DataFrame | np.ndarray, method: str = "label"
) -> Tuple[np.ndarray, Dict[str, "LabelEncoder | Dict[str, float]"]]:
    """Encode categorical columns in *features* using the specified method.

    Parameters
    ----------
    features : pandas.DataFrame, polars.DataFrame or numpy.ndarray
        Input feature matrix. String, categorical and other non-numeric columns are
        encoded. Dates and durations are numbers, not categories: they are converted
        to floats that keep their order, with missing entries as NaN.
    method : {{"label", "frequency"}}, optional
        Encoding strategy.

    Returns
    -------
    numpy.ndarray
        Encoded feature matrix.
    dict
        Mapping from column names to encoders. If several encoded columns share a
        name, the entry belongs to the last one.
    """
    encoded, encoders = encode_frame(as_pandas(features), method)
    if all(_is_plain(dtype) for dtype in encoded.dtypes):
        return encoded.to_numpy(), encoders  # keeps an all-integer table integer
    return to_matrix(encoded), encoders
