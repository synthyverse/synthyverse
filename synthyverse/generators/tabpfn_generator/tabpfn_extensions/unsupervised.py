#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
#  from https://github.com/PriorLabs/tabpfn-extensions/blob/main/src/tabpfn_extensions/unsupervised/unsupervised.py

"""TabPFNUnsupervisedModel: Unsupervised learning capabilities for TabPFN.

This module enables TabPFN to be used for unsupervised learning tasks
including missing value imputation, outlier detection, and synthetic data
generation. It leverages TabPFN's probabilistic nature to model joint data
distributions without training labels.

Key features:
- Missing value imputation with probabilistic sampling
- Outlier detection based on feature-wise probability estimation
- Synthetic data generation with controllable randomness
- Compatibility with both TabPFN and TabPFN-client backends
- Support for mixed data types (categorical and numerical features)
- Flexible permutation-based approach for feature dependencies
- Optional Directed Acyclic Graph (DAG) of inter-feature dependencies for
  causally-informed synthesis / imputation

Example usage:
    ```python
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

    # Create TabPFN models for classification and regression
    clf = TabPFNClassifier()
    reg = TabPFNRegressor()

    # Create the unsupervised model
    model = TabPFNUnsupervisedModel(tabpfn_clf=clf, tabpfn_reg=reg)

    # Fit the model on data without labels
    model.fit(X_train)

    # Different unsupervised tasks
    X_imputed = model.impute(X_with_missing_values)  # Fill missing values
    outlier_scores = model.outliers(X_test)          # Detect outliers
    X_synthetic = model.generate_synthetic_data(100)  # Generate new samples
    ```
"""

from __future__ import annotations

import copy
import os
import random
from graphlib import CycleError, TopologicalSorter
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
from tqdm import tqdm

# Import TabPFN models from extensions (which handles backend compatibility)
from .utils import (  # type: ignore
    TabPFNClassifier,
    TabPFNRegressor,
    get_max_num_classes,
    infer_categorical_features,
)


def _resolve_dag_order(
    dag: dict[int, list[int]],
    all_features: list[int],
) -> tuple[list[int], dict[int, list[int]]]:
    """Topologically order ``all_features`` according to ``dag``.

    Returns ``(ordered, full_dag)`` where ``ordered`` is a permutation of
    ``all_features`` consistent with the DAG, and ``full_dag`` is a defensive
    copy of ``dag``.

    ``dag`` must specify every feature in ``all_features`` as a key; a feature
    without parents must be stated explicitly with an empty list. Silently
    defaulting absent features to no parents would make them independent of
    everything else, which is rarely what a caller passing a partial DAG
    intends — so incomplete DAGs are rejected instead.

    The caller's ``dag`` is **not** mutated. On a cyclic graph we raise
    ``ValueError`` with the cycle path embedded in the message — easier for a
    user to debug than the raw stdlib ``CycleError`` traceback.
    """
    valid = set(all_features)
    unknown = (set(dag) | {p for parents in dag.values() for p in parents}) - valid
    if unknown:
        raise ValueError(
            f"DAG references unknown feature indices {sorted(unknown)}; "
            f"valid indices are {sorted(valid)}.",
        )
    missing = valid - set(dag)
    if missing:
        raise ValueError(
            f"DAG must specify every feature; features {sorted(missing)} are "
            f"missing. Map a feature to an empty list (e.g. {{{min(missing)}: []}}) "
            "to model it without parents (sampled marginally).",
        )
    full_dag = {i: list(dag[i]) for i in all_features}
    try:
        ordered = list(TopologicalSorter(full_dag).static_order())
    except CycleError as exc:
        cycle = exc.args[1] if len(exc.args) > 1 else exc.args[0]
        raise ValueError(f"DAG contains a cycle through features: {cycle}") from exc
    return ordered, full_dag


class TabPFNUnsupervisedModel(BaseEstimator):
    """TabPFN experiments model for imputation, outlier detection, and synthetic data generation.

    This model combines a TabPFNClassifier for categorical features and a TabPFNRegressor for
    numerical features to perform various experiments learning tasks on tabular data.

    Parameters:
        tabpfn_clf : TabPFNClassifier, optional
            TabPFNClassifier instance for handling categorical features. If not provided, the model
            assumes that there are no categorical features in the data.

        tabpfn_reg : TabPFNRegressor, optional
            TabPFNRegressor instance for handling numerical features. If not provided, the model
            assumes that there are no numerical features in the data.

    Attributes:
        categorical_features : list
            List of indices of categorical features in the input data.

    Examples:
    ```python title="Example"
    >>> tabpfn_clf = TabPFNClassifier()
    >>> tabpfn_reg = TabPFNRegressor()
    >>> model = TabPFNUnsupervisedModel(tabpfn_clf, tabpfn_reg)
    >>>
    >>> X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    >>> model.fit(X)
    >>>
    >>> X_imputed = model.impute(X)
    >>> X_outliers = model.outliers(X)
    >>> X_synthetic = model.generate_synthetic_data(n_samples=100)
    ```
    """

    def _more_tags(self):
        return {"allow_nan": True}

    def __init__(
        self,
        tabpfn_clf: TabPFNClassifier,
        tabpfn_reg: TabPFNRegressor,
    ) -> None:
        """Initialize the TabPFNUnsupervisedModel.

        Args:
            tabpfn_clf : TabPFNClassifier
                TabPFNClassifier instance for handling categorical features.

            tabpfn_reg : TabPFNRegressor
                TabPFNRegressor instance for handling numerical features.

        Raises:
            ValueError
                If both tabpfn_clf and tabpfn_reg are None.
        """
        # A raise (not assert) so the check survives `python -O`. One may be
        # None when the table is exclusively categorical/numerical; if a
        # missing model is later actually needed, ``density_`` raises a clear
        # error pointing at the column that needs it.
        if tabpfn_clf is None and tabpfn_reg is None:
            raise ValueError(
                "At least one of `tabpfn_clf` or `tabpfn_reg` must be provided; "
                "both are None.",
            )

        self.tabpfn_clf = tabpfn_clf
        self.tabpfn_reg = tabpfn_reg
        self.estimators = [self.tabpfn_clf, self.tabpfn_reg]

        self.categorical_features: list[int] = []

    def set_categorical_features(self, categorical_features: list[int]) -> None:
        """Set categorical feature indices for the model.

        Args:
            categorical_features: List of indices of categorical features
        """
        self.categorical_features = categorical_features
        for estimator in self.estimators:
            if hasattr(estimator, "set_categorical_features"):
                try:
                    estimator.set_categorical_features(categorical_features)
                except AttributeError:
                    # Estimator has the attribute but it's not callable
                    pass
                except TypeError:
                    # Wrong argument type
                    pass
                except ValueError:
                    # Invalid values in categorical_features
                    pass

    # First implementation of fit - will be replaced by the updated version below

    def init_model_and_get_model_config(self) -> None:
        """Initialize TabPFN models for use in unsupervised learning.

        This function provides compatibility with different TabPFN implementations.
        It tries to initialize the model using the appropriate method based on the
        TabPFN implementation in use.

        Raises:
            RuntimeError: If model initialization fails
        """
        for estimator in self.estimators:
            if estimator is None:
                continue

            try:
                # First try the direct method (original TabPFN implementation)
                if hasattr(estimator, "init_model_and_get_model_config"):
                    estimator.init_model_and_get_model_config()

                # For TabPFN models from our unified import system (or v2), we need to ensure
                # they're initialized without requiring specific methods
                # Check if the model has a model attribute (TabPFN package)
                # This is a no-op for most implementations and is just to ensure compatibility
                elif hasattr(estimator, "model") and estimator.model is None:
                    # Call predict once to initialize the model
                    _ = estimator.predict(torch.zeros((1, 2)))

                    # For client implementations, there's no additional initialization needed
                    # The model will be initialized on first prediction call
            except Exception as e:
                raise RuntimeError(f"Failed to initialize model: {e}") from e

    # Add the method to the TabPFNClassifier and TabPFNRegressor if they don't have it
    def _ensure_init_model_method(self):
        """Ensure all estimators have the init_model_and_get_model_config method."""
        for idx, estimator in enumerate(self.estimators):
            if estimator is None:
                continue

            # Skip if the estimator already has the method
            if hasattr(estimator, "init_model_and_get_model_config"):
                continue

            # Add a compatibility wrapper method to the estimator
            def init_wrapper(est=estimator):
                """Compatibility wrapper for init_model_and_get_model_config."""
                # For TabPFN models, ensure they're initialized by calling predict once
                if hasattr(est, "model") and est.model is None:
                    _ = est.predict(torch.zeros((1, 2)))
                # For client implementations, there's nothing to do

            # Add the method to the estimator
            estimator.init_model_and_get_model_config = init_wrapper

            # Update the estimator in the list
            self.estimators[idx] = estimator

    def fit(
        self,
        X: np.ndarray | torch.Tensor | pd.DataFrame,
        y: np.ndarray | torch.Tensor | pd.Series | None = None,
    ) -> TabPFNUnsupervisedModel:
        """Fit the model to the input data.

        Args:
            X: Union[np.ndarray, torch.Tensor, pd.DataFrame]
                Input data to fit the model, shape (n_samples, n_features).

            y: Optional[Union[np.ndarray, torch.Tensor, pd.Series]], default=None
                Target values, shape (n_samples,). Optional since this is an unsupervised model.

        Returns:
            TabPFNUnsupervisedModel
                Fitted model instance (self).
        """
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
        elif isinstance(X, pd.DataFrame):
            X = torch.tensor(X.values, dtype=torch.float32)

        self.X_ = copy.deepcopy(X)

        # Ensure y is not None and doesn't contain NaN values
        if y is not None:
            # Create a dummy y if none is provided
            y_clean = copy.deepcopy(y)
            # Replace any NaN values with zeros
            if torch.is_tensor(y_clean):
                if torch.isnan(y_clean).any():
                    y_clean = torch.nan_to_num(y_clean, nan=0.0)
            elif hasattr(y_clean, "numpy"):
                arr = y_clean.numpy()
                if np.isnan(arr).any():
                    arr = np.nan_to_num(arr, nan=0.0)
                    y_clean = torch.tensor(arr)
        else:
            # Create a dummy target with zeros if none is provided
            y_clean = torch.zeros(X.shape[0])

        self.y = y_clean

        # Get a numpy array from X for feature inference
        X_np = X
        if torch.is_tensor(X_np):
            X_np = X_np.cpu().numpy()

        self.categorical_features = infer_categorical_features(
            X_np,
            self.categorical_features,
        )

        # Ensure all estimators have the init_model_and_get_model_config method
        self._ensure_init_model_method()

        return self

    def impute_(
        self,
        X: torch.Tensor,
        t: float = 0.000000001,
        n_permutations: int = 10,
        condition_on_all_features: bool = True,
        dag: dict[int, list[int]] | None = None,
        fast_mode: bool = False,
    ) -> torch.Tensor:
        """Impute missing values (np.nan) in X by sampling all cells independently from the trained models.

        Parameters:
            X: torch.Tensor
                Input data of shape (n_samples, n_features) with missing values encoded as np.nan
            t: float, default=0.000000001
                Temperature for sampling from the imputation distribution, lower values are more deterministic
            n_permutations: int, default=10
                Number of permutations to use for imputation
            condition_on_all_features: bool, default=True
                Whether to condition on all other features (True) or only previous features (False)
            dag: dict[int, list[int]] | None, default=None
                Optional Directed Acyclic Graph mapping each column index to its
                list of parent column indices (i.e. the features it depends on).
                When provided, columns are imputed in topological order and each
                column is conditioned on exactly its DAG parents. Mutually
                exclusive with ``condition_on_all_features=True``. Every feature
                must appear as a key; map a feature to an empty list to impute
                it without conditioning.
            fast_mode: bool, default=False
                Whether to use faster settings for testing

        Returns:
            torch.Tensor: Imputed data with missing values replaced

        Raises:
            ValueError: If ``dag`` is combined with ``condition_on_all_features=True``,
                contains a cycle, or does not specify every feature.
        """
        n_features = X.shape[1]
        all_features = list(range(n_features))

        X_fit = self.X_
        impute_X = copy.deepcopy(X)

        # When a DAG is supplied, take a local copy (no caller mutation) and a
        # topological order; iterate parents before children.
        full_dag: dict[int, list[int]] | None = None
        topo_order: list[int] | None = None
        if dag is not None:
            if condition_on_all_features:
                raise ValueError(
                    "`dag` is mutually exclusive with `condition_on_all_features=True`;"
                    " pass condition_on_all_features=False when supplying a DAG."
                )
            topo_order, full_dag = _resolve_dag_order(dag, all_features)

        columns_with_nan = [
            col_idx
            for col_idx in all_features
            if torch.isnan(impute_X[:, col_idx]).any()
        ]
        if topo_order is not None:
            with_nan_set = set(columns_with_nan)
            columns_with_nan = [c for c in topo_order if c in with_nan_set]

        for column_idx in tqdm(columns_with_nan):
            y_predict = impute_X[:, column_idx]
            if full_dag is not None:
                conditional_idx = full_dag[column_idx]
            elif not condition_on_all_features:
                conditional_idx = all_features[:column_idx] if column_idx > 0 else []
            else:
                conditional_idx = list(set(range(X.shape[1])) - {column_idx})

            X_where_y_is_nan = impute_X[torch.isnan(y_predict)]
            X_where_y_is_nan = X_where_y_is_nan.reshape(-1, impute_X.shape[1])

            densities: list[Any] = []
            # Use fewer permutations in fast mode
            actual_n_permutations = 1 if fast_mode else n_permutations

            for perm in efficient_random_permutation(
                conditional_idx,
                actual_n_permutations,
            ):
                perm = (*perm, column_idx)
                _, pred = self.impute_single_permutation_(
                    X_where_y_is_nan,
                    perm,
                    t,
                    condition_on_all_features,
                )
                densities.append(pred)

            if not self.use_classifier_(column_idx, X_fit[:, column_idx]):
                pred_merged = densities[0][
                    "criterion"
                ].average_bar_distributions_into_this(
                    [d["criterion"] for d in densities],
                    [
                        (
                            d["logits"].clone().detach()
                            if torch.is_tensor(d["logits"])
                            else torch.tensor(d["logits"])
                        )
                        for d in densities
                    ],
                )
                pred_sampled = densities[0]["criterion"].sample(pred_merged, t=t)
                if column_idx in self.categorical_features:
                    # Regression fallback for categories above the class limit.
                    y_fit = X_fit[:, column_idx]
                    pred_sampled = pred_sampled.round().clamp(
                        y_fit.min().to(pred_sampled), y_fit.max().to(pred_sampled)
                    )
            else:
                # Convert numpy arrays to tensors if necessary before stacking
                tensor_densities = [
                    torch.as_tensor(d, dtype=torch.float32) for d in densities
                ]
                pred = torch.stack(tensor_densities).mean(dim=0)
                pred_sampled = (
                    torch.distributions.Categorical(probs=pred).sample().float()
                )

            impute_X[torch.isnan(y_predict), column_idx] = pred_sampled.to(y_predict)

        return impute_X

    def impute_single_permutation_(
        self,
        X: torch.Tensor,
        feature_permutation: list[int] | tuple[int, ...],
        t: float = 0.000000001,
        condition_on_all_features: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Impute missing values (np.nan) in X by sampling all cells independently from the trained models.

        :param X: Input data of the shape (num_examples, num_features) with missing values encoded as np.nan
        :param t: Temperature for sampling from the imputation distribution, lower values are more deterministic
        :return: Imputed data, with missing values replaced
        """
        X_fit = self.X_
        impute_X = copy.deepcopy(X)

        for i in range(len(feature_permutation)):
            column_idx = feature_permutation[i]

            if not condition_on_all_features:
                conditional_idx = feature_permutation[:i] if i > 0 else []
            else:
                conditional_idx = list(set(range(X.shape[1])) - {column_idx})

            y_predict = impute_X[:, column_idx]

            if torch.isnan(y_predict).sum() == 0:
                continue

            X_where_y_is_nan = impute_X[torch.isnan(y_predict)]
            X_where_y_is_nan = X_where_y_is_nan.reshape(-1, impute_X.shape[1])

            model, X_predict, _ = self.density_(
                X_where_y_is_nan,
                X_fit,
                conditional_idx,
                column_idx,
            )

            pred, pred_sampled = self.sample_from_model_prediction_(
                column_idx,
                X_fit,
                model,
                X_predict,
                t,
            )

            impute_X[torch.isnan(y_predict), column_idx] = pred_sampled.to(y_predict)

        return impute_X, pred

    def sample_from_model_prediction_(
        self,
        column_idx: int,
        X_fit: torch.Tensor,
        model: Any,
        X_predict: torch.Tensor,
        t: float,
    ) -> tuple[dict[str, Any] | torch.Tensor, torch.Tensor]:
        """Sample values from a model's prediction distribution.

        Args:
            column_idx: Index of the column being predicted
            X_fit: Training data used to determine feature type
            model: The trained model (classifier or regressor)
            X_predict: Input data for prediction
            t: Temperature parameter for sampling (lower values = more deterministic)

        Returns:
            tuple containing:
                - The raw prediction output (dictionary for regressors, tensor for classifiers)
                - The sampled values as a tensor
        """
        if not self.use_classifier_(column_idx, X_fit[:, column_idx]):
            pred = model.predict(X_predict.numpy(), output_type="full")
            # Proper tensor construction to avoid warnings
            logits = pred["logits"]
            logits_tensor = (
                logits.clone().detach()
                if torch.is_tensor(logits)
                else torch.as_tensor(logits)
            )
            pred_sampled = pred["criterion"].sample(logits_tensor, t=t)
            if column_idx in self.categorical_features:
                # Regression fallback for categories above the class limit.
                y_fit = X_fit[:, column_idx]
                pred_sampled = pred_sampled.round().clamp(
                    y_fit.min().to(pred_sampled), y_fit.max().to(pred_sampled)
                )
        else:
            pred_np = model.predict_proba(X_predict.numpy())
            # Proper tensor construction to avoid warnings
            probs_tensor = torch.as_tensor(pred_np, dtype=torch.float32)
            pred_sampled = (
                torch.distributions.Categorical(probs=probs_tensor).sample().float()
            )
            pred = probs_tensor

        return pred, pred_sampled

    def use_classifier_(self, column_idx: int, y: torch.Tensor | np.ndarray) -> bool:
        """Determine whether to use a classifier or regressor for a feature.

        Args:
            column_idx: Index of the column to check
            y: Values of the feature

        Returns:
            bool: True if a classifier should be used, False for a regressor
        """
        is_categorical = column_idx in self.categorical_features
        if self.tabpfn_clf is None:
            # No classifier was provided: surface categorical columns so
            # density_ raises a clear "missing tabpfn_clf" error rather than
            # silently routing categorical data to the regressor; numerical
            # columns go to the regressor as usual.
            return is_categorical
        # Use the classifier only when both constraints hold:
        #   (a) the column is categorical, and
        #   (b) the classifier can actually predict that many classes
        #       (a TabPFN clf always reports a limit; None means no inherent
        #       limit, e.g. a non-TabPFN estimator).
        max_classes = get_max_num_classes(self.tabpfn_clf)
        # torch.unique stays on-device; np.unique raises on CUDA/MPS tensors.
        n_unique = torch.unique(y).numel() if torch.is_tensor(y) else len(np.unique(y))
        return is_categorical and (max_classes is None or n_unique <= max_classes)

    def density_(
        self,
        X_predict: torch.Tensor,
        X_fit: torch.Tensor,
        conditional_idx: list[int],
        column_idx: int,
    ) -> tuple[Any, torch.Tensor, torch.Tensor]:
        """Generate density predictions for a specific feature based on other features.

        This internal method is used by the imputation and outlier detection algorithms
        to model the conditional probability distribution of one feature given others.

        Args:
            X_predict: Input data for which to make predictions
            X_fit: Training data to fit the model
            conditional_idx: Indices of features to condition on
            column_idx: Index of the feature to predict

        Returns:
            tuple containing:
                - The fitted model (classifier or regressor)
                - The filtered features used for prediction
                - The target feature values to predict
        """
        # Initialize model if needed
        self.init_model_and_get_model_config()

        # Only rows whose target column is observed can serve as labeled context
        # for that column. Rows whose target is NaN carry no usable label: they
        # were previously kept with a fabricated 0 label (see nan_to_num below),
        # which biases the fit toward 0 and — when the fit data is the same data
        # being imputed — leaks the query rows into their own training context.
        # Dropping them addresses both. This is a no-op when the fit data has no
        # missing targets (e.g. fitting on complete reference data, the
        # recommended imputation workflow, or outlier detection on complete
        # data). If the target column is entirely missing there is no signal to
        # learn from, so we fall back to the previous behaviour rather than
        # failing the whole call.
        target_observed = ~torch.isnan(X_fit[:, column_idx])
        if target_observed.any() and not target_observed.all():
            X_fit = X_fit[target_observed]

        if len(conditional_idx) > 0:
            # If not the first feature, use all previous features
            mask = torch.zeros_like(X_fit).bool()
            mask[:, conditional_idx] = True
            X_fit, y_fit = X_fit[mask], X_fit[:, column_idx]
            X_fit = X_fit.reshape(mask.shape[0], -1)

            mask = torch.zeros_like(X_predict).bool()
            mask[:, conditional_idx] = True
            X_predict, y_predict = X_predict[mask], X_predict[:, column_idx]
            X_predict = X_predict.reshape(mask.shape[0], -1)
        else:
            # If the first feature, use a zero feature as input
            # Because of preprocessing, we can't use a zero feature, so we use a random feature
            # dtype override: X_fit/X_predict may be integer tensors (e.g.
            # categorical-only data), for which randn_like is undefined
            X_fit, y_fit = (
                torch.randn_like(X_fit[:, 0:1], dtype=torch.float32),
                X_fit[:, column_idx],
            )
            X_predict, y_predict = (
                torch.randn_like(X_predict[:, 0:1], dtype=torch.float32),
                X_predict[:, column_idx],
            )

        use_clf = self.use_classifier_(column_idx, y_fit)
        model = self.tabpfn_clf if use_clf else self.tabpfn_reg
        if model is None:
            needed, estimator = (
                ("categorical", "tabpfn_clf=TabPFNClassifier(...)")
                if use_clf
                else ("numerical", "tabpfn_reg=TabPFNRegressor(...)")
            )
            raise ValueError(
                f"Column {column_idx} needs the {needed} model, but it was not "
                f"provided. Pass `{estimator}` to TabPFNUnsupervisedModel.",
            )
        # Handle potential nan values in y_fit
        y_fit_np = y_fit.numpy() if hasattr(y_fit, "numpy") else y_fit
        if np.isnan(y_fit_np).any():
            y_fit_np = np.nan_to_num(y_fit_np, nan=0.0)

        X_fit_np = X_fit.numpy() if hasattr(X_fit, "numpy") else X_fit

        if use_clf:
            y_fit_np = y_fit_np.astype(int)
            y_predict = y_predict.long()

        model.fit(X_fit_np, y_fit_np)

        return model, X_predict, y_predict

    def generate_synthetic_data(
        self,
        n_samples: int = 100,
        t: float = 1.0,
        n_permutations: int = 3,
        dag: dict[int, list[int]] | None = None,
    ) -> torch.Tensor:
        """Generate synthetic tabular data samples using the fitted TabPFN models.

        This method uses imputation to create synthetic data, starting with a matrix of NaN
        values and filling in each feature sequentially. Samples are generated feature by
        feature in a single pass, with each feature conditioned on previously generated features.

        Parameters:
            n_samples: int, default=100
                Number of synthetic samples to generate

            t: float, default=1.0
                Temperature parameter for sampling. Controls randomness:
                - Higher values (e.g., 1.0) produce more diverse samples
                - Lower values (e.g., 0.1) produce more deterministic samples

            n_permutations: int, default=3
                Number of feature permutations to use for generation
                More permutations may provide more robust results but increase computation time

            dag: dict[int, list[int]] | None, default=None
                Optional Directed Acyclic Graph mapping each column index to the
                list of column indices it depends on. When provided, columns are
                generated in topological order and each column is conditioned on
                its DAG parents only. Every column must appear as a key; map a
                column to an empty list to sample it marginally. Useful for
                causally-informed synthesis.

        Returns:
            torch.Tensor:
                Generated synthetic data of shape (n_samples, n_features)

        Raises:
            AssertionError:
                If the model is not fitted (self.X_ does not exist)
            ValueError:
                If ``dag`` contains a cycle or does not specify every feature
        """
        # TODO: Test generating one feature at a time, with train data only for that feature
        #       and previously generated features, similar to the outliers method
        assert hasattr(
            self,
            "X_",
        ), "You need to fit the model before generating synthetic data"

        # Check if running in test mode
        fast_mode = os.environ.get("FAST_TEST_MODE", "0") == "1"

        # Use smaller number of samples in fast mode
        if fast_mode and n_samples > 10:
            n_samples = 5

        # Use fewer permutations in fast mode
        actual_n_permutations = 1 if fast_mode else n_permutations

        X = torch.zeros(n_samples, self.X_.shape[1]) * np.nan
        return self.impute_(
            X,
            t=t,
            condition_on_all_features=False,
            n_permutations=actual_n_permutations,
            dag=dag,
            fast_mode=fast_mode,
        )


def efficient_random_permutation(
    indices: list[int],
    n_permutations: int = 10,
) -> list[tuple[int, ...]]:
    """Generate multiple unique random permutations of the given indices.

    Args:
        indices: List of indices to permute
        n_permutations: Number of unique permutations to generate

    Returns:
        List of unique permutations
    """
    perms: list[tuple[int, ...]] = []
    n_iter = 0
    max_iterations = n_permutations * 10  # Set a limit to avoid infinite loops

    while len(perms) < n_permutations and n_iter < max_iterations:
        perm = efficient_random_permutation_(indices)
        if perm not in perms:
            perms.append(perm)
        n_iter += 1

    return perms


def efficient_random_permutation_(indices: list[int]) -> tuple[int, ...]:
    """Generate a single random permutation from the given indices.

    Args:
        indices: List of indices to permute

    Returns:
        A tuple representing a random permutation of the input indices
    """
    # Create a copy of the list to avoid modifying the original
    permutation = list(indices)

    # Shuffle the list in-place using Fisher-Yates algorithm
    for i in range(len(indices) - 1, 0, -1):
        # Pick a random index from 0 to i
        j = random.randint(0, i)
        # Swap elements at i and j
        permutation[i], permutation[j] = permutation[j], permutation[i]

    return tuple(permutation)
