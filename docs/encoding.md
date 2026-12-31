# Encoding Utilities

The `pymutualinfo.encoding` module provides helpers for transforming categorical features into a numeric representation. These encodings are primarily used as a preprocessing step before computing mutual information scores.

## `encode_features`

```python
encode_features(features: pd.DataFrame | pl.DataFrame | np.ndarray, method: str = "label") -> Tuple[np.ndarray, Dict[str, LabelEncoder | Dict[str, float]]]
```

Encodes all non-numeric columns in `features` using one of two strategies:

* `label` – uses scikit‑learn's `LabelEncoder` to convert each unique category to an integer value.
* `frequency` – replaces each category with its frequency in the column. Categories of equal
  size get the same number. The scoring functions keep them apart, so for them `"label"` and
  `"frequency"` give the same scores. They differ here, and for scores with
  `discrete_features=False`, which bins the frequencies as numbers.

If rare categories behave differently from common ones and there are very many of them, add the size of the
category as a column. The scores then see both:

```python
X["shop_size"] = X["shop"].map(X["shop"].value_counts())
```

`encoding="frequency", discrete_features=False` scores the sizes only, and bins every other column too.

### Parameters

| Name | Type | Description |
|------|------|-------------|
| `features` | `pandas.DataFrame`, `polars.DataFrame` or `numpy.ndarray` | The input feature matrix. String, categorical and other non-numeric columns are encoded. Dates and durations are converted to numbers instead. |
| `method` | `"label"` or `"frequency"` | Selects the encoding strategy. Defaults to `"label"`. |

### Returns

A tuple containing the encoded feature matrix and a mapping of column names to their corresponding encoders. When `method="frequency"`, the mapping contains dictionaries from category value to frequency. For `label` encoding, scikit‑learn `LabelEncoder` instances are returned.

### Example

```python
import pandas as pd
from pymutualinfo.encoding import encode_features

raw = pd.DataFrame({
    "color": ["red", "blue", "red"],
    "size": ["S", "M", "L"],
})
encoded, encoders = encode_features(raw, method="label")
```

After running the above code, `encoded` is a NumPy array containing numeric values for the categorical columns and `encoders` holds the mapping objects used to perform the transformation.

