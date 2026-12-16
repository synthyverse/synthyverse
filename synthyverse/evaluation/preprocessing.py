from collections.abc import Iterable, Mapping
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
)


class GowerLikePreprocessor:
    """Transform tabular data into the internal mixed-type metric space.

    Numerical features are min-max scaled to [0, 1] using a reference dataset.
    Discrete features are one-hot encoded and divided by two, so an L1 distance
    of two one-hot columns contributes one categorical mismatch.
    """

    def __init__(
        self,
        discrete_features: Optional[list] = None,
        categorical_handle_unknown: str = "error",
    ):
        self.discrete_features = list(discrete_features or [])
        self.categorical_handle_unknown = categorical_handle_unknown

    def fit(
        self,
        reference_data: pd.DataFrame,
        categorical_fit_data: Optional[Iterable[pd.DataFrame]] = None,
    ):
        self.columns_ = reference_data.columns.tolist()
        self._validate_feature_columns(reference_data, "reference_data")

        self.numerical_features_ = [
            col for col in self.columns_ if col not in self.discrete_features
        ]
        if not self.discrete_features and not self.numerical_features_:
            raise ValueError("Metric preprocessing requires at least one feature.")

        self.categorical_encoder_ = None
        if self.discrete_features:
            fit_frames = list(categorical_fit_data or [reference_data])
            for idx, frame in enumerate(fit_frames):
                self._validate_feature_columns(frame, f"categorical_fit_data[{idx}]")
            self.categorical_encoder_ = OneHotEncoder(
                sparse_output=False,
                handle_unknown=self.categorical_handle_unknown,
            )
            self.categorical_encoder_.fit(
                pd.concat(
                    [frame[self.discrete_features] for frame in fit_frames],
                    axis=0,
                )
            )

        self.numerical_scaler_ = None
        if self.numerical_features_:
            self.numerical_scaler_ = MinMaxScaler()
            self.numerical_scaler_.fit(reference_data[self.numerical_features_])

        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        self._validate_is_fitted()
        self._validate_feature_columns(data, "data")

        parts = []
        if self.categorical_encoder_ is not None:
            categorical = self.categorical_encoder_.transform(
                data[self.discrete_features]
            )
            parts.append(categorical / 2)
        if self.numerical_scaler_ is not None:
            parts.append(
                self.numerical_scaler_.transform(data[self.numerical_features_])
            )
        return np.concatenate(parts, axis=1)

    def _validate_feature_columns(self, data: pd.DataFrame, data_name: str):
        missing = [col for col in self.discrete_features if col not in data.columns]
        if missing:
            raise ValueError(f"{data_name} is missing discrete columns: {missing}.")

        if hasattr(self, "columns_"):
            missing = [col for col in self.columns_ if col not in data.columns]
            if missing:
                raise ValueError(f"{data_name} is missing columns: {missing}.")

    def _validate_is_fitted(self):
        if not hasattr(self, "columns_"):
            raise ValueError("GowerLikePreprocessor must be fitted before transform.")


class AtomBinner:
    """Bin one numeric column into at most ``k`` codes, giving point masses their own bins.

    ``fit`` learns, from the reference data, the atom values (each gets its own bin) and the
    quantile edges of the remaining rows. ``transform`` applies exactly that partition to any
    data, so two tables binned with the same fitted object are directly comparable.

    Fitting rules (on the non-missing values; if missing values occur, one of the ``k`` slots is
    reserved for them):

    - At most ``k`` distinct values: every value is an atom.
    - Otherwise every value holding at least 1/k of the rows is an atom. The remaining rows are
      split into ``max(1, min(k - n_atoms, n_unique_rest, round(share_rest * k)))`` quantile bins
      (duplicate edges dropped); the outer bins are open-ended, so values outside the fitted range
      fall into the end bins.

    Codes: 0 is missing. The other codes are ordered by the median of the fitted values in each
    bin, so they increase with value and can be used as ordinal inputs. A remainder bin without
    fitted rows (when every fitted value is an atom) collects values never seen in the fitted
    data and is ordered last. ``n_codes_`` counts all codes including these two, so it can exceed
    ``k``; at most ``k`` codes are occupied on the fitted data.

    Args:
        k (int): Maximum number of codes on the fitted data, missing included. Default: 10.
        atol (float): Absolute tolerance for matching a value to an atom. Default: 0.0 (exact).
    """

    def __init__(self, k: int = 10, atol: float = 0.0):
        self.k, self.atol = k, atol

    def fit(self, x: pd.Series) -> "AtomBinner":
        """Learn the atoms, the remainder bin edges and the code order from ``x``.

        Args:
            x (pd.Series): Reference values of one numeric column.

        Returns:
            AtomBinner: The fitted binner.
        """
        v = x.dropna().to_numpy(dtype=float)
        k = self.k - 1 if len(v) < len(x) else self.k
        vals, counts = np.unique(v, return_counts=True)
        if len(vals) <= k:
            self.atoms_, self.inner_edges_ = vals, np.empty(0)
            return self._order_codes(x)
        self.atoms_ = vals[counts / len(v) >= 1.0 / k]
        rest = v[~np.isin(v, self.atoms_)]
        q = max(1, min(k - len(self.atoms_), len(np.unique(rest)), round(len(rest) / len(v) * k)))
        edges = np.unique(np.quantile(rest, np.linspace(0, 1, q + 1)))
        self.inner_edges_ = edges[1:-1]
        return self._order_codes(x)

    def _order_codes(self, x: pd.Series) -> "AtomBinner":
        """Renumber the bins by the median of their fitted values, so codes increase with value."""
        self.remap_ = None
        raw = self._raw_codes(x)
        v = x.to_numpy(dtype=float, na_value=np.nan)
        med = np.full(self.n_codes_, np.inf)
        for c in np.unique(raw[raw > 0]):
            med[c] = np.median(v[raw == c])
        order = np.argsort(med[1:], kind="stable") + 1
        self.remap_ = np.zeros(self.n_codes_, dtype=int)
        self.remap_[order] = np.arange(1, self.n_codes_)
        return self

    def transform(self, x: pd.Series) -> np.ndarray:
        """Map values to the fitted codes.

        Args:
            x (pd.Series): Values of the same column, e.g. real or synthetic data.

        Returns:
            np.ndarray: Integer codes, 0 for missing values.
        """
        return self.remap_[self._raw_codes(x)]

    def fit_transform(self, x: pd.Series) -> np.ndarray:
        """Fit on ``x`` and return its codes.

        Args:
            x (pd.Series): Reference values of one numeric column.

        Returns:
            np.ndarray: Integer codes, 0 for missing values.
        """
        return self.fit(x).transform(x)

    def _raw_codes(self, x: pd.Series) -> np.ndarray:
        v = x.to_numpy(dtype=float, na_value=np.nan)
        codes = np.zeros(len(v), dtype=int)
        ok = ~np.isnan(v)
        codes[ok] = 1 + len(self.atoms_) + np.searchsorted(self.inner_edges_, v[ok], side="right")
        for i, a in enumerate(self.atoms_):
            codes[ok & np.isclose(v, a, rtol=0.0, atol=self.atol)] = 1 + i
        return codes

    @property
    def n_codes_(self) -> int:
        """Number of codes: missing, atoms, and remainder bins."""
        return 1 + len(self.atoms_) + len(self.inner_edges_) + 1


def bin_numerical_columns(
    real: pd.DataFrame,
    syn: pd.DataFrame,
    columns: list,
    n_bins: int,
    skip_constant: bool = False,
    fit_data: pd.DataFrame = None,
    random_state: int = 0,
    bin_strategy: str = "uniform",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Discretize numerical columns of real and synthetic data with bins fitted on ``fit_data``.

    Args:
        real (pd.DataFrame): Real data.
        syn (pd.DataFrame): Synthetic data.
        columns (list): Numerical columns to bin.
        n_bins (int): Number of bins (maximum number of codes for "atom_quantile").
        skip_constant (bool): Leave columns that are constant in ``fit_data`` unbinned.
        fit_data (pd.DataFrame): Data the bins are fitted on. Default: ``real``.
        random_state (int): Seed for KBinsDiscretizer (unused by "atom_quantile").
        bin_strategy (str): "uniform" or "quantile" (sklearn KBinsDiscretizer, no subsampling,
            ordinal codes from 0), or "atom_quantile" (:class:`AtomBinner` per column: values
            holding at least 1/n_bins of the rows get their own bin, the rest is quantile-binned;
            code 0 is reserved for missing values). Default: "uniform".

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Copies of ``real`` and ``syn`` with binned columns.
    """
    real_binned = real.copy()
    syn_binned = syn.copy()
    fit_data = real if fit_data is None else fit_data

    if not columns or n_bins < 2:
        return real_binned, syn_binned

    if skip_constant:
        columns = [
            col for col in columns if fit_data[col].min() != fit_data[col].max()
        ]
        if not columns:
            return real_binned, syn_binned

    if bin_strategy == "atom_quantile":
        for col in columns:
            binner = AtomBinner(k=n_bins).fit(fit_data[col])
            real_binned[col] = binner.transform(real[col])
            syn_binned[col] = binner.transform(syn[col])
        return real_binned, syn_binned

    discretizer = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy=bin_strategy,
        random_state=random_state,
        subsample=None,
    )
    discretizer.fit(fit_data[columns])
    real_binned[columns] = discretizer.transform(real[columns])
    syn_binned[columns] = discretizer.transform(syn[columns])
    return real_binned, syn_binned


def empirical_discrete_distribution(
    x: np.ndarray,
    y: np.ndarray,
    dropna: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    s1 = pd.Series(np.asarray(x))
    s2 = pd.Series(np.asarray(y))
    p = s1.value_counts(normalize=True, dropna=dropna)
    q = s2.value_counts(normalize=True, dropna=dropna)
    support = p.index.union(q.index)
    p = p.reindex(support, fill_value=0.0).to_numpy(dtype=float)
    q = q.reindex(support, fill_value=0.0).to_numpy(dtype=float)
    return p, q


def gower_like_transform(
    data: Mapping[str, pd.DataFrame],
    reference_data: pd.DataFrame,
    discrete_features: Optional[list] = None,
    categorical_fit_data: Optional[Iterable[pd.DataFrame]] = None,
    categorical_handle_unknown: str = "error",
) -> dict[str, np.ndarray]:
    """Fit the internal metric preprocessor and transform named datasets."""
    transformer = GowerLikePreprocessor(
        discrete_features=discrete_features,
        categorical_handle_unknown=categorical_handle_unknown,
    ).fit(reference_data, categorical_fit_data=categorical_fit_data)
    return {name: transformer.transform(df) for name, df in data.items()}


def fast_gower_transform(
    data: Mapping[str, pd.DataFrame],
    reference_data: pd.DataFrame,
    discrete_features: Optional[list] = None,
    categorical_fit_data: Optional[Iterable[pd.DataFrame]] = None,
    numerical_fit_data: Optional[Iterable[pd.DataFrame]] = None,
) -> dict[str, pd.DataFrame]:
    """Min-max scale numericals and integer-code categoricals for Gower k-NN.

    Numerical features are scaled with the min/max of ``numerical_fit_data``,
    which should contain only real data. The Gower distance unit then does
    not depend on the synthetic data being evaluated: results stay comparable
    across generators and robust to synthetic outliers. Transformed values are
    clipped to [0, 1] (required by ``FaissGowerNN``), so out-of-range
    synthetic values saturate at the real min/max. Missing values stay NaN.

    Args:
        data: Named datasets to transform.
        reference_data: Dataset defining the column order and, by default,
            the categorical vocabulary and numerical range.
        discrete_features: Categorical columns; all others are numerical.
        categorical_fit_data: Frames used to fit the categorical codes.
            Defaults to ``[reference_data]``.
        numerical_fit_data: Real-data frames whose joint min/max defines the
            numerical scaling. Defaults to ``[reference_data]``.

    Returns:
        Dict mapping each name in ``data`` to its transformed DataFrame.
    """
    discrete_features = list(discrete_features or [])
    columns = reference_data.columns.tolist()
    numerical_features = [col for col in columns if col not in discrete_features]

    scaler = None
    if numerical_features:
        num_frames = list(numerical_fit_data or [reference_data])
        scaler = MinMaxScaler().fit(
            pd.concat([df[numerical_features] for df in num_frames], axis=0)
        )

    encoder = None
    if discrete_features:
        fit_frames = list(categorical_fit_data or [reference_data])
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-2,
            encoded_missing_value=-1,
        ).fit(
            pd.concat([df[discrete_features] for df in fit_frames], axis=0)
        )

    transformed = {}
    for name, df in data.items():
        out = pd.DataFrame(index=df.index)
        if numerical_features:
            out[numerical_features] = np.clip(
                scaler.transform(df[numerical_features]), 0.0, 1.0
            )
        if discrete_features:
            categorical = encoder.transform(df[discrete_features]).astype(np.int32)
            categorical[df[discrete_features].isna().to_numpy()] = -1
            out[discrete_features] = categorical
        transformed[name] = out[columns]
    return transformed
