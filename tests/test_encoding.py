import numpy as np
import pandas as pd
import pytest

from pymutualinfo import select_features_by_mutual_information
from pymutualinfo.encoding import encode_features


def test_label_encoding_dataframe():
    df = pd.DataFrame({"num": [1, 2, 3], "cat": ["a", "b", "a"]})
    encoded, encoders = encode_features(df.copy(), method="label")
    assert encoded.shape == (3, 2)
    assert isinstance(encoders["cat"], object)
    assert set(np.unique(encoded[:, 1])).issubset({0, 1})


def test_frequency_encoding_array():
    arr = np.array([[1, "x"], [2, "x"], [3, "y"]], dtype=object)
    encoded, encoders = encode_features(arr, method="frequency")
    assert encoded.shape == (3, 2)
    assert isinstance(encoders[1], dict)
    assert np.isclose(encoded[:, 1].sum(), 5 / 3)


def test_encoding_does_not_mutate_input_dataframe():
    df = pd.DataFrame({"num": [1, 2, 3], "cat": ["a", "b", "a"]})
    encode_features(df, method="label")
    assert df["cat"].tolist() == ["a", "b", "a"]


def test_numeric_columns_in_object_array_are_not_encoded():
    arr = np.array([[1, "x"], [2, "x"], [10, "y"]], dtype=object)
    encoded, encoders = encode_features(arr, method="label")
    assert 0 not in encoders
    assert encoded[:, 0].astype(float).tolist() == [1.0, 2.0, 10.0]


def test_invalid_method_raises():
    df = pd.DataFrame({"cat": ["a", "b"]})
    try:
        encode_features(df, method="onehot")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_invalid_input_type_raises():
    try:
        encode_features([[1, 2]])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_frequency_encoding_scores_tell_categories_of_equal_size_apart():
    rng = np.random.default_rng(0)
    order = rng.permutation(1_000)
    X = pd.DataFrame({"town": np.repeat([f"t{i:02d}" for i in range(20)], 50)[order]})
    y = np.repeat(np.arange(20) % 2, 50)[order]
    label = select_features_by_mutual_information(X, y, encoding="label")
    frequency = select_features_by_mutual_information(X, y, encoding="frequency")
    assert frequency == pytest.approx(label, abs=1e-12) and label[0] > 0.6
    encoded, _ = encode_features(X, method="frequency")
    assert np.all(encoded == 0.05)  # the public encoder returns plain frequencies


def test_type_hints_can_be_resolved():
    import inspect
    import typing

    import pymutualinfo.encoding as encoding

    for _, function in inspect.getmembers(encoding, inspect.isfunction):
        typing.get_type_hints(function)
