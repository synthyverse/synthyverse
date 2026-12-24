# Third-party notice: selected fidelity metrics include upstream-derived code.
# See THIRD_PARTY_NOTICES.md for attribution, NOTICE, and modification details.
import numpy as np
import pandas as pd
import os
import json
import warnings
from collections import Counter
from itertools import combinations
from math import ceil

# from geomloss import SamplesLoss
# import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, cpu_count, delayed
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import train_test_split

from scipy.stats import (
    spearmanr,
    pearsonr,
    chi2_contingency,
    wasserstein_distance,
)

from .base import BaseMetric
from .ml import cv_ml_task, ml_task, resolve_model_name
from .distances import (
    FaissGowerNN,
    js_robust,
    kld,
    knn_distances,
    ksd,
    l1,
    l2 as l2_distance,
    pairwise_l1,
    tvd,
    wsd,
)
from .preprocessing import (
    bin_numerical_columns,
    empirical_discrete_distribution,
    fast_gower_transform,
    gower_like_transform,
)


def _map_with_threads(func, args, n_jobs: int, n_tasks: int) -> list:
    if n_jobs < 0:
        n_jobs = max(1, cpu_count() + 1 + n_jobs)
    n_jobs = min(n_jobs, n_tasks)
    if n_jobs <= 1:
        return [func(*task) for task in args]
    return Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(func)(*task) for task in args
    )


class ClassifierTwoSampleTest(BaseMetric):
    """ROCAUC score of a classifier that distinguishes synthetic from real data.

    Scores closer to 0.5 indicate better quality synthetic data (harder to distinguish from real).

    Args:
        random_state (int): Random seed for reproducibility. Default: 0.
        model_name (str): Classifier family. Supported values include "xgboost",
            "randomforest", "decisiontree", "linearregression", and "svm",
            including some common aliases. Every model except for XGBoost is a scikit-learn classifier. Default: "xgboost".
        model_params (dict): Classifier parameters passed to the selected estimator.
            If None, XGBoost uses {"n_estimators": 500, "early_stopping_rounds": 30}
            and other models use no extra parameters.
        nfold (int): Number of cross-validation folds. Default: 3.
        test_repeats (int): Number of synthetic subsamples to score against X_test
            when X_test is provided. Each repeat uses a different sampling and
            evaluation seed. Default: 3.
        scoring (str): "cv" for cross-validation or "holdout" for an
            80:20 train/test split. With XGBoost early stopping, 1/8 of the
            training split is reserved for validation. "cv_holdout" uses CV on
            the 80% training split to select XGBoost boosting rounds, then
            retrains on that split and scores on the 20% test split. Falls back
            to "holdout" with a warning without XGBoost early stopping.
            Default: "cv".

    Outputs:
        "c2st.auc" and, when X_test is provided, "c2st.test.auc";
        lower scores indicate better fidelity.

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import ClassifierTwoSampleTest
        >>>
        >>> # Prepare data
        >>> X_train = pd.DataFrame(...)
        >>> X_test = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> # Create metric
        >>> metric = ClassifierTwoSampleTest(
        ...     random_state=42
        ... )
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(X_train, X_syn, discrete_features=discrete_features)
    """

    name = "c2st"

    def __init__(
        self,
        model_name: str = "xgboost",
        model_params: dict = None,
        nfold: int = 3,
        random_state: int = 0,
        test_repeats: int = 3,
        scoring: str = "cv",
    ):
        super().__init__(random_state=random_state)
        if scoring not in {"cv", "holdout", "cv_holdout"}:
            raise ValueError('scoring must be "cv", "holdout", or "cv_holdout".')
        self.scoring = scoring
        self.nfold = int(nfold)
        if self.nfold < 2:
            raise ValueError("nfold must be >= 2.")
        self.test_repeats = int(test_repeats)
        if self.test_repeats < 1:
            raise ValueError("test_repeats must be >= 1.")
        self.model_name = model_name
        if model_params is None:
            self.model_params = (
                {"n_estimators": 500, "early_stopping_rounds": 30}
                if resolve_model_name(model_name) == "xgboost"
                else {}
            )
        else:
            self.model_params = model_params.copy()
        if self.scoring == "cv_holdout" and (
            resolve_model_name(self.model_name) != "xgboost"
            or self.model_params.get("early_stopping_rounds") is None
        ):
            warnings.warn(
                'scoring="cv_holdout" requires XGBoost with early_stopping_rounds; '
                'falling back to "holdout".',
                UserWarning,
                stacklevel=2,
            )
            self.scoring = "holdout"

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        result = {
            f"{self.name}.auc": self._score_split(
                X, X_syn, discrete_features, self.random_state
            ),
        }

        if X_test is not None:
            if len(X_syn) < len(X_test):
                raise ValueError(
                    "ClassifierTwoSampleTest requires X_syn to have at least as "
                    "many rows as X_test when computing the test score."
                )

            test_scores = []
            for repeat in range(self.test_repeats):
                syn_sample = X_syn.sample(
                    n=len(X_test),
                    replace=False,
                    random_state=self.random_state + repeat,
                )
                test_scores.append(
                    self._score_split(
                        X_test,
                        syn_sample,
                        discrete_features,
                        self.random_state + repeat,
                    )
                )
            result[f"{self.name}.test.auc"] = float(np.mean(test_scores))

        return result

    def _score_split(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        discrete_features: list,
        random_state: int,
    ) -> float:
        x_train = pd.concat([real, syn], ignore_index=True).copy()
        y_train = pd.concat(
            [pd.Series([0] * len(real)), pd.Series([1] * len(syn))],
            ignore_index=True,
        )
        if self.scoring in {"holdout", "cv_holdout"}:
            x_train, x_test, y_train, y_test = train_test_split(
                x_train,
                y_train,
                test_size=0.2,
                stratify=y_train,
                random_state=random_state,
            )
            x_val = y_val = None
            model_params = self.model_params.copy()
            if self.scoring == "cv_holdout":
                cv_result = cv_ml_task(
                    x_train,
                    y_train,
                    discrete_features,
                    task="binary",
                    model_name=self.model_name,
                    model_params=model_params,
                    random_state=random_state,
                    score_fn="auc",
                    nfold=self.nfold,
                )
                model_params["n_estimators"] = cv_result["n_estimators"]
                model_params.pop("early_stopping_rounds")
                model_params.pop("num_boost_round", None)
            elif (
                resolve_model_name(self.model_name) == "xgboost"
                and self.model_params.get("early_stopping_rounds") is not None
            ):
                x_train, x_val, y_train, y_val = train_test_split(
                    x_train,
                    y_train,
                    test_size=1 / 8,
                    stratify=y_train,
                    random_state=random_state,
                )
            return ml_task(
                x_train,
                x_test,
                y_train,
                y_test,
                discrete_features,
                task="binary",
                model_name=self.model_name,
                model_params=model_params,
                random_state=random_state,
                score_fns=["auc"],
                X_val=x_val,
                y_val=y_val,
            )["auc"]

        minority_class_size = min(len(real), len(syn))
        if minority_class_size < 2:
            raise ValueError(
                "ClassifierTwoSampleTest requires at least two real and two "
                "synthetic rows for stratified cross-validation."
            )
        nfold = min(self.nfold, minority_class_size)

        return cv_ml_task(
            x_train,
            y_train,
            discrete_features,
            task="binary",
            model_name=self.model_name,
            model_params=self.model_params,
            random_state=random_state,
            score_fn="auc",
            nfold=nfold,
        )["auc"]


class AlphaPrecisionBetaRecall(BaseMetric):
    """Integrated alpha-precision / beta-coverage scores.

    Computes alpha-precision and beta-coverage curves over a grid of alpha
    values, then returns the integrated Delta-precision-alpha and
    Delta-coverage-beta scores from Alaa et al. (2022).

    Paper: "How faithful is your synthetic data? sample-level metrics for evaluating and auditing generative models" by Alaa et al. (2022).

    Based on the implementation from the synthcity Python library: https://github.com/vanderschaarlab/synthcity/.

    Args:
        k (int): Number of nearest neighbors to use in Beta-Recall. Default: 5.
        random_state (int): Random seed for reproducibility. Default: 0.

    Outputs:
        Integrated scores under
        ``"alphaprecisionbetarecall.precision"`` and
        ``"alphaprecisionbetarecall.recall"``.

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import AlphaPrecisionBetaRecall
        >>>
        >>> # Prepare data
        >>> X_real = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> # Create metric
        >>> metric = AlphaPrecisionBetaRecall(
        ...     k=5
        ... )
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(X_real, X_syn, discrete_features=discrete_features)
    """

    name = "alphaprecisionbetarecall"

    def __init__(self, k: int = 5, random_state: int = 0):
        super().__init__(random_state=random_state)
        self.k = int(k)
        if self.k < 1:
            raise ValueError("AlphaPrecisionBetaRecall requires k >= 1.")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        if self.k >= len(X):
            raise ValueError(
                "AlphaPrecisionBetaRecall requires k to be smaller than the "
                f"number of real rows ({self.k} >= {len(X)})."
            )
        data = gower_like_transform(
            {"rd": X, "sd": X_syn},
            reference_data=X,
            discrete_features=discrete_features,
            categorical_fit_data=[X, X_syn],
        )

        x_rd = data["rd"]
        x_sd = data["sd"]
        nn_data = fast_gower_transform(
            {"rd": X, "sd": X_syn},
            reference_data=X,
            discrete_features=discrete_features,
            categorical_fit_data=[X, X_syn],
            numerical_fit_data=[X],
        )
        rd_metric = nn_data["rd"]
        sd_metric = nn_data["sd"]
        emb_center = np.mean(x_rd, axis=0)

        n_steps = 30
        alphas = np.linspace(0, 1, n_steps)

        # Radii = np.quantile(np.sqrt(np.sum((x_rd - emb_center) ** 2, axis=1)), alphas)
        # Use L1 distance in the mixed-type feature space.
        Radii = np.quantile(l1(x_rd, emb_center), alphas)

        synth_center = np.mean(x_sd, axis=0)

        alpha_precision_curve = []
        beta_coverage_curve = []

        # synth_to_center = np.sqrt(np.sum((x_sd - emb_center) ** 2, axis=1))
        # Use L1 distance in the mixed-type feature space.
        synth_to_center = l1(x_sd, emb_center)

        nbrs_real = FaissGowerNN(categorical_cols=discrete_features).fit(rd_metric)
        real_to_real, _ = nbrs_real.kneighbors(X=None, k=self.k)

        nbrs_synth = FaissGowerNN(categorical_cols=discrete_features).fit(sd_metric)
        real_to_synth, real_to_synth_args = nbrs_synth.kneighbors(rd_metric, k=1)

        real_to_real = real_to_real[:, self.k - 1].reshape(-1)
        real_to_synth = real_to_synth.reshape(-1)
        real_to_synth_args = real_to_synth_args.reshape(-1)

        real_synth_closest = x_sd[real_to_synth_args]

        # real_synth_closest_d = np.sqrt(
        #     np.sum((real_synth_closest - synth_center) ** 2, axis=1)
        # )
        # Use L1 distance in the mixed-type feature space.
        real_synth_closest_d = l1(real_synth_closest, synth_center)

        closest_synth_Radii = np.quantile(real_synth_closest_d, alphas)

        for k in range(len(Radii)):
            precision_audit_mask = synth_to_center <= Radii[k]
            alpha_precision = np.mean(precision_audit_mask)

            beta_coverage = np.mean(
                (
                    (real_to_synth <= real_to_real)
                    * (real_synth_closest_d <= closest_synth_Radii[k])
                )
            )

            alpha_precision_curve.append(alpha_precision)
            beta_coverage_curve.append(beta_coverage)

        Delta_precision_alpha = 1 - np.sum(
            np.abs(np.array(alphas) - np.array(alpha_precision_curve))
        ) / np.sum(alphas)

        Delta_coverage_beta = 1 - np.sum(
            np.abs(np.array(alphas) - np.array(beta_coverage_curve))
        ) / np.sum(alphas)

        return {
            f"{self.name}.precision": float(Delta_precision_alpha),
            f"{self.name}.recall": float(Delta_coverage_beta),
        }


class PRDC(BaseMetric):
    """Precision, Recall, Density, and Coverage for tabular synthetic data.

    Paper: "Reliable fidelity and diversity metrics for generative models" by Naeem et al. (2020).

    Args:
        k (int): Number of nearest neighbours used to estimate each
            sample's manifold radius. Default: 5.
        n_jobs (int): Number of parallel jobs for sklearn pairwise distances.
            Default: -1.
        random_state (int): Random seed for reproducibility. Default: 0.

    Outputs:
        "prdc.precision", "prdc.recall", "prdc.density", and
        "prdc.coverage".

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import PRDC
        >>>
        >>> metric = PRDC(k=5)
        >>> results = metric.evaluate(X_train, X_syn, discrete_features=["category_col"])
    """

    name = "prdc"

    def __init__(
        self,
        k: int = 5,
        n_jobs: int = -1,
        random_state: int = 0,
    ):
        super().__init__(random_state=random_state)
        self.nearest_k = int(k)
        self.n_jobs = int(n_jobs)

        if self.nearest_k < 1:
            raise ValueError("k must be >= 1.")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        if len(X) <= self.nearest_k or len(X_syn) <= self.nearest_k:
            raise ValueError(
                "PRDC requires k to be smaller than both the real and "
                "synthetic sample sizes."
            )

        data = gower_like_transform(
            {"real": X, "syn": X_syn},
            reference_data=X,
            discrete_features=discrete_features,
            categorical_fit_data=[X, X_syn],
        )

        real_features = data["real"]
        syn_features = data["syn"]
        if not np.isfinite(real_features).all() or not np.isfinite(syn_features).all():
            raise ValueError("PRDC requires finite metric features.")

        real_radii = knn_distances(real_features, self.nearest_k, n_jobs=self.n_jobs)
        syn_radii = knn_distances(syn_features, self.nearest_k, n_jobs=self.n_jobs)
        distance_real_syn = pairwise_l1(real_features, syn_features, n_jobs=self.n_jobs)

        real_manifold_membership = distance_real_syn < np.expand_dims(real_radii, 1)
        syn_manifold_membership = distance_real_syn < np.expand_dims(syn_radii, 0)

        precision = real_manifold_membership.any(axis=0).mean()
        recall = syn_manifold_membership.any(axis=1).mean()
        density = real_manifold_membership.sum(axis=0).mean() / float(self.nearest_k)
        coverage = (distance_real_syn.min(axis=1) < real_radii).mean()

        return {
            f"{self.name}.precision": float(precision),
            f"{self.name}.recall": float(recall),
            f"{self.name}.density": float(density),
            f"{self.name}.coverage": float(coverage),
        }


# class Wasserstein:
#     """Multivariate Wasserstein distance between real and synthetic samples.

#     Sinkhorn approximation of the Wasserstein-1 distance using a Gower-like cost function.

#     Args:
#         discrete_features (list): List of discrete/categorical feature names. Default: [].
#         blur (float): Entropic regularization scale passed to GeomLoss
#             ``SamplesLoss``. Smaller values are closer to exact optimal
#             transport but can be slower or less stable. Default: 0.001.
#         scaling (float): GeomLoss epsilon-scaling ratio. Default: 0.5.
#         debias (bool): Whether to use the debiased Sinkhorn divergence form,
#             which returns zero for identical empirical distributions. Default: True.
#         backend (str): GeomLoss backend. The default "online" backend streams
#             pairwise costs through KeOps and avoids materializing the full
#             sample-by-sample cost matrix. Use "tensorized" only for small
#             datasets or debugging. Default: "online".
#     Example:
#         >>> import pandas as pd
#         >>> from synthyverse.evaluation import Wasserstein
#         >>>
#         >>> metric = Wasserstein(discrete_features=["category_col"])
#         >>> results = metric.evaluate(X_train, X_syn)
#     """

#     name = "wasserstein"

#     def __init__(
#         self,
#         discrete_features: list = None,
#         blur: float = 0.001,
#         scaling: float = 0.5,
#         debias: bool = True,
#         backend: str = "online",
#     ):
#         super().__init__()
#         self.discrete_features = (
#             list(discrete_features) if discrete_features is not None else []
#         )
#         self.blur = float(blur)
#         self.scaling = float(scaling)
#         self.debias = bool(debias)
#         self.backend = backend

#         if self.blur <= 0.0:
#             raise ValueError("blur must be > 0 for GeomLoss SamplesLoss.")
#         if self.scaling <= 0.0 or self.scaling >= 1.0:
#             raise ValueError("scaling must be in (0, 1).")
#         if self.backend not in {"online", "multiscale", "tensorized"}:
#             raise ValueError(
#                 'backend must be one of "online", "multiscale", or "tensorized".'
#             )

#     def evaluate(self, X_train: pd.DataFrame, X_syn: pd.DataFrame):
#         """Evaluate synthetic data using multivariate Wasserstein distance.

#         Args:
#             X_train: Real training data as a pandas DataFrame.
#             X_syn: Synthetic data as a pandas DataFrame.

#         Returns:
#             dict: Dictionary with key:
#                 - "wasserstein.w1": Wasserstein-1 distance with L1 ground cost
#         """
#         if len(X_train) == 0 or len(X_syn) == 0:
#             raise ValueError("Wasserstein requires non-empty X_train and X_syn.")

#         data = gower_like_transform(
#             {"train": X_train, "syn": X_syn},
#             reference_data=X_train,
#             discrete_features=self.discrete_features,
#             categorical_fit_data=[X_train, X_syn],
#         )

#         x_train = data["train"]
#         x_syn = data["syn"]
#         if not np.isfinite(x_train).all() or not np.isfinite(x_syn).all():
#             raise ValueError("Wasserstein requires finite metric features.")

#         return {
#             f"{self.name}.w1": float(self._samples_loss(x_train, x_syn)),
#         }

#     def _samples_loss(self, x_train: np.ndarray, x_syn: np.ndarray) -> float:
#         device = "cuda" if torch.cuda.is_available() else "cpu"
#         tensor_kwargs = {"dtype": torch.float32, "device": device}

#         x_train_t = torch.as_tensor(np.ascontiguousarray(x_train), **tensor_kwargs)
#         x_syn_t = torch.as_tensor(np.ascontiguousarray(x_syn), **tensor_kwargs)

#         loss = SamplesLoss(
#             loss="sinkhorn",
#             p=1,
#             blur=self.blur,
#             scaling=self.scaling,
#             cost=self._l1_cost(),
#             debias=self.debias,
#             backend=self.backend,
#         )

#         with torch.no_grad():
#             value = loss(x_train_t, x_syn_t)
#         return value.detach().cpu().item()

#     @staticmethod
#     def _l1_cost_matrix(x, y):
#         return (x[:, :, None, :] - y[:, None, :, :]).abs().sum(dim=-1)

#     def _l1_cost(self):
#         if self.backend == "tensorized":
#             return self._l1_cost_matrix
#         return "Sum(Abs(X-Y))"


class ShapeTrend(BaseMetric):
    """Low-level implementation of the Column Shape and Column Pair Trend scores
    from the SDMetrics library (https://docs.sdv.dev/sdmetrics/).


    Args:
        numerical_correlation (str): Correlation method for numerical-numerical pairs.
            One of "spearman" or "pearson". Default: "pearson".
        n_bins_numerical (int): Number of bins used to discretize numerical
            features for mixed-pair trends. Must be >= 2. Default: 20.
        random_state (int): Random seed for reproducibility. Default: 0.

    Outputs:
        "shapetrend.<split>.shape" and "shapetrend.<split>.trend".

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import ShapeTrend
        >>>
        >>> # Prepare data
        >>> X_train = pd.DataFrame(...)
        >>> X_test = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> # Create metric
        >>> metric = ShapeTrend()
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(X=X_train, X_syn=X_syn, discrete_features=discrete_features)
        >>> results_with_test = metric.evaluate(
        ...     X=X_train, X_syn=X_syn, X_test=X_test, discrete_features=discrete_features
        ... )
    """

    name = "shapetrend"

    def __init__(
        self,
        numerical_correlation: str = "pearson",
        n_bins_numerical: int = 20,
        random_state: int = 0,
    ):
        super().__init__(random_state=random_state)
        self.numerical_correlation = numerical_correlation.lower()
        self.n_bins_numerical = int(n_bins_numerical)

        if self.numerical_correlation not in {"pearson", "spearman"}:
            raise ValueError('numerical_correlation must be "pearson" or "spearman"')
        if self.n_bins_numerical < 2:
            raise ValueError("n_bins_numerical must be >= 2")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        self.discrete_features = discrete_features
        result = {}
        splits = [("train", X, X_syn)]
        if X_test is not None:
            splits.append(("test", X_test, X_syn))

        for split, real, syn in splits:
            scores = self._evaluate_split(real, syn)
            result.update({f"{self.name}.{split}.{k}": v for k, v in scores.items()})
        return result

    def _evaluate_split(self, real: pd.DataFrame, syn: pd.DataFrame) -> dict:
        rd = real.copy()
        sd = syn[real.columns].copy()
        cols = rd.columns.tolist()
        numerical_features = [c for c in cols if c not in self.discrete_features]
        categorical_features = [c for c in cols if c in self.discrete_features]

        shape_scores = []
        for col in cols:
            if col in self.discrete_features:
                rd_dist, sd_dist = empirical_discrete_distribution(
                    rd[col].to_numpy(),
                    sd[col].to_numpy(),
                    dropna=True,
                )
                shape_scores.append(1.0 - tvd(rd_dist, sd_dist))
            else:
                shape_scores.append(1.0 - ksd(rd[col].to_numpy(), sd[col].to_numpy()))
        shape = float(np.mean(shape_scores)) if shape_scores else np.nan

        rd_binned, sd_binned = rd, sd
        if numerical_features and categorical_features:
            rd_binned, sd_binned = bin_numerical_columns(
                rd,
                sd,
                numerical_features,
                self.n_bins_numerical,
                random_state=self.random_state,
            )

        trend_scores = []
        for ci, cj in combinations(cols, 2):
            trend_scores.append(self._trend_score(rd, sd, rd_binned, sd_binned, ci, cj))

        if trend_scores:
            trend = float(np.mean(trend_scores))
        else:
            warnings.warn(
                "ShapeTrend trend is undefined for fewer than two columns.",
                RuntimeWarning,
                stacklevel=2,
            )
            trend = np.nan
        return {
            "shape": float(shape),
            "trend": float(trend),
        }

    def _trend_score(
        self,
        rd: pd.DataFrame,
        sd: pd.DataFrame,
        rd_binned: pd.DataFrame,
        sd_binned: pd.DataFrame,
        c1: str,
        c2: str,
    ) -> float:
        c1_cat = c1 in self.discrete_features
        c2_cat = c2 in self.discrete_features

        if not c1_cat and not c2_cat:
            corr_rd = self._num_corr(rd[c1], rd[c2])
            corr_sd = self._num_corr(sd[c1], sd[c2])
            return 1.0 - abs(corr_sd - corr_rd) / 2.0

        real_x = rd[c1] if c1_cat else rd_binned[c1]
        syn_x = sd[c1] if c1_cat else sd_binned[c1]
        real_y = rd[c2] if c2_cat else rd_binned[c2]
        syn_y = sd[c2] if c2_cat else sd_binned[c2]

        return 1.0 - self._contingency_tvd(real_x, real_y, syn_x, syn_y)

    def _num_corr(self, s1: pd.Series, s2: pd.Series) -> float:
        if s1.nunique() < 2 or s2.nunique() < 2:
            return 0.0

        if self.numerical_correlation == "spearman":
            corr = spearmanr(s1, s2).statistic
        else:
            corr = pearsonr(s1, s2).statistic

        return float(corr)

    def _contingency_tvd(
        self,
        real_x: pd.Series,
        real_y: pd.Series,
        syn_x: pd.Series,
        syn_y: pd.Series,
    ) -> float:
        row_order = pd.Index(pd.concat([real_x, syn_x], ignore_index=True).unique())
        col_order = pd.Index(pd.concat([real_y, syn_y], ignore_index=True).unique())

        real_table = pd.crosstab(real_x, real_y, normalize=True)
        syn_table = pd.crosstab(syn_x, syn_y, normalize=True)
        real_table = real_table.reindex(
            index=row_order, columns=col_order, fill_value=0.0
        )
        syn_table = syn_table.reindex(
            index=row_order, columns=col_order, fill_value=0.0
        )
        return tvd(
            real_table.to_numpy().ravel(),
            syn_table.to_numpy().ravel(),
        )


class Marginals(BaseMetric):
    """Per-column distributional distance between real and synthetic marginals.

    Computes distance metrics for each column independently and returns
    per-feature distances, means, and medians for numerical and categorical
    features separately.
    Numerical distance functions: Wasserstein (wsd), Jensen-Shannon distance
    (jsd), Kolmogorov-Smirnov statistic (ks), Total Variation distance (tvd),
    and Kullback-Leibler divergence (kld).
    Categorical distance functions: Jensen-Shannon distance (jsd), Total
    Variation distance (tvd), and Kullback-Leibler divergence (kld).
    For histogram-based metrics (jsd, tvd, kld) on numerical features, values are
    discretized into equal-width bins before comparison.

    Lower scores indicate better fidelity to the real marginals.

    Args:
        n_bins_numerical (int): Number of equal-width bins used when discretizing
            numerical features for jsd/tvd/kld. Must be >= 2. Default: 20.
        random_state (int): Random seed for reproducibility. Default: 0.
        n_jobs (int): Number of joblib workers for scoring columns. The
            default of 1 runs serially. Negative values follow joblib
            conventions, with -1 using all available CPUs. The worker count
            is capped at the number of columns.

    Outputs:
        "marginals.<split>.<type>.<distance>.features" contains a list of
        distances in input dataframe column order within each type ("num" or
        "cat"), plus ".mean" and ".median" summaries.

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import Marginals
        >>>
        >>> # Prepare data
        >>> X_train = pd.DataFrame(...)
        >>> X_test = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> # Create metric
        >>> metric = Marginals()
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(X=X_train, X_syn=X_syn, X_test=X_test, discrete_features=discrete_features)
    """

    name = "marginals"
    numerical_distances = ("wsd", "jsd", "ks", "tvd", "kld")
    categorical_distances = ("jsd", "tvd", "kld")

    def __init__(
        self,
        n_bins_numerical: int = 20,
        random_state: int = 0,
        n_jobs: int = 1,
    ):
        super().__init__(random_state=random_state)
        self.n_bins_numerical = int(n_bins_numerical)
        if self.n_bins_numerical < 2:
            raise ValueError("n_bins_numerical must be >= 2")
        self.n_jobs = n_jobs
        if self.n_jobs == 0:
            raise ValueError("n_jobs must be nonzero")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        result = {}
        splits = [("train", X, X_syn)]
        if X_test is not None:
            splits.append(("test", X_test, X_syn))

        for split, real, syn in splits:
            scores = self._evaluate_split(real, syn, X, discrete_features)
            result.update({f"{self.name}.{split}.{k}": v for k, v in scores.items()})
        return result

    def _evaluate_split(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        bin_reference: pd.DataFrame,
        discrete_features: list,
    ) -> dict:
        numerical_features = [c for c in real.columns if c not in discrete_features]
        categorical_features = [c for c in real.columns if c in discrete_features]

        dist_func = {
            "wsd": wsd,
            "jsd": js_robust,
            "kld": kld,
            "ks": ksd,
            "tvd": tvd,
        }

        rd_binned, sd_binned = real, syn
        if numerical_features:
            rd_binned, sd_binned = bin_numerical_columns(
                real,
                syn,
                numerical_features,
                min(len(bin_reference), self.n_bins_numerical),
                skip_constant=True,
                fit_data=bin_reference,
                random_state=self.random_state,
            )

        def score_column(real_values, syn_values, binned_real, binned_syn, distances):
            rd_dist, sd_dist = empirical_discrete_distribution(binned_real, binned_syn)
            scores = {}
            for distance in distances:
                if distance in ("jsd", "tvd", "kld"):
                    value = dist_func[distance](sd_dist, rd_dist)
                else:
                    value = dist_func[distance](syn_values, real_values)
                scores[distance] = float(value)
            return scores

        groups = (
            ("num", numerical_features, self.numerical_distances),
            ("cat", categorical_features, self.categorical_distances),
        )
        column_distances = {
            col: distances
            for _, features, distances in groups
            for col in features
        }
        column_args = (
            (
                real[col].to_numpy() if col not in discrete_features else None,
                syn[col].to_numpy() if col not in discrete_features else None,
                rd_binned[col].to_numpy(),
                sd_binned[col].to_numpy(),
                distances,
            )
            for col, distances in column_distances.items()
        )
        column_scores = _map_with_threads(
            score_column, column_args, self.n_jobs, len(column_distances)
        )
        scores_by_column = dict(zip(column_distances, column_scores))

        result = {}
        for kind, features, distances in groups:
            for distance in distances:
                values = [scores_by_column[col][distance] for col in features]
                prefix = f"{kind}.{distance}"
                result[f"{prefix}.features"] = values
                result[f"{prefix}.mean"] = float(np.mean(values)) if values else np.nan
                result[f"{prefix}.median"] = float(np.median(values)) if values else np.nan

        return result


class MarginalTails(BaseMetric):
    """Evaluates the tails of univariate distributions.

    Numerical features. For each numerical feature, the tails are defined by quantiles of the
    real reference data (lower_q and upper_q). Lower tails contain values <= the
    cutoff, upper tails values >= the cutoff. Three scores are computed per
    quantile level:

    - mass: absolute difference between real and synthetic data in the
      probability mass beyond the cutoff.
    - quantiles: absolute difference between the real cutoff and the
      synthetic quantile at the same level, divided by the real standard
      deviation.
    - wsd: Wasserstein distance between the tails of the real and synthetic
      data, divided by the real standard deviation. Each dataset's tail is
      defined by its own quantile, and tail values are expressed as distances
      from that dataset's own cutoff. It compares the shape of the tails
      independently of their location and mass, and is never empty.

    Numerical scores are returned per feature, with means and medians over
    numerical features. Features that are constant in the real reference data
    are ignored. If a score cannot be computed for any feature, its summaries
    are NaN.

    Categorical features. For each discrete feature, the tail T is the set of
    categories c with real frequency P(c) <= cat_q. Missing values count as a
    category; categories that occur only in the synthetic data are never in
    the tail. With P and S the real and synthetic frequencies, three scores
    are computed:

    - mass: absolute difference between real and synthetic data in the
      share of rows in the tail, |P(T) - S(T)|, as for numerical features.
    - tvd: total variation distance between P and S restricted to T.
    - jsd: Jensen-Shannon distance (base 2, in [0, 1]; the square root of
      the divergence, as in Marginals) between P and S restricted to T.

    For tvd and jsd, P and S are renormalized to the tail, so they measure
    whether the generator reproduces the relative frequencies among the rare
    categories, independent of the total tail mass. If the synthetic data
    contains no tail category at all, mass is P(T) and tvd and jsd are 1
    (their maximum).

    mass requires at least one tail category, tvd and jsd at least two.
    Otherwise a feature's score is NaN and the feature is excluded from that
    score's mean and median. The NaN stand-ins keep the per-feature lists
    aligned with the discrete features in input column order. The number of
    features each score is defined for is reported as
    "cat.<score>.n_features", since it varies across datasets.

    The "train" split uses training data as the real reference; the "test"
    split uses test data. Each split uses its reference quantiles, standard
    deviations and category frequencies. The "test" scores show how far the
    synthetic tails are from held-out real data.

    Lower scores indicate better fidelity of the generated tails.

    Args:
        lower_q (tuple[float]): Quantile levels in (0, 1) defining the lower
            tails. May be empty. Default: (0.05,).
        upper_q (tuple[float]): Quantile levels in (0, 1) defining the upper
            tails. May be empty, but not together with lower_q. The numbers of
            lower and upper levels need not match. Default: (0.95,).
        cat_q (float): Frequency threshold in (0, 1) defining the tail of
            categorical features: categories with real frequency <= cat_q.
            Default: 0.05.
        random_state (int): Random seed for reproducibility. Default: 0.
        n_jobs (int): Number of joblib workers for numerical tail scores. The
            default of 1 runs serially. Negative values follow joblib
            conventions. The worker count is capped at the number of
            eligible numerical columns.

    Outputs:
        "tails.<split>.<score>_q<q>.features" contains a list of scores in input
        dataframe column order, excluding discrete and constant features,
        plus ".mean" and ".median" summaries for each numerical score (mass,
        quantiles, wsd) and quantile level q.
        "tails.<split>.cat.<score>.features" contains a list of scores for the
        discrete features in input dataframe column order (NaN where the
        score is undefined), plus ".mean" and ".median" summaries and
        ".n_features" (number of features the score is defined for) for each
        categorical score (mass, tvd, jsd).
        "tails.<split>.cat.tail_size.features" lists the number of tail
        categories per discrete feature.
        <split> is "train" (training vs synthetic) or "test" (test vs
        synthetic data, only if X_test is given).

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import MarginalTails
        >>>
        >>> # Prepare data
        >>> X_train = pd.DataFrame(...)
        >>> X_test = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> # Create metric
        >>> metric = MarginalTails(lower_q=(0.01, 0.05), upper_q=(0.95,), cat_q=0.05)
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(X=X_train, X_syn=X_syn, X_test=X_test, discrete_features=discrete_features)
    """

    name = "tails"

    def __init__(
        self,
        lower_q: tuple[float] = (0.05,),
        upper_q: tuple[float] = (0.95,),
        cat_q: float = 0.05,
        random_state: int = 0,
        n_jobs: int = 1,
    ):
        super().__init__(random_state=random_state)
        for name, qs in (("lower_q", lower_q), ("upper_q", upper_q)):
            if any(not 0 < q < 1 for q in qs):
                raise ValueError(f"{name} values must be in (0, 1).")
        if not (len(lower_q) or len(upper_q)):
            raise ValueError("At least one of lower_q and upper_q must be non-empty.")
        if not 0 < cat_q < 1:
            raise ValueError("cat_q must be in (0, 1).")
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.cat_q = cat_q
        self.n_jobs = n_jobs
        if self.n_jobs == 0:
            raise ValueError("n_jobs must be nonzero")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        result = {}
        splits = [("train", X, X_syn)]
        if X_test is not None:
            splits.append(("test", X_test, X_syn))

        for split, real, syn in splits:
            scores = self._evaluate_split(real, syn, discrete_features)
            result.update({f"{self.name}.{split}.{k}": v for k, v in scores.items()})
        return result

    def _evaluate_split(
        self, real: pd.DataFrame, syn: pd.DataFrame, discrete_features: list
    ) -> dict:
        # tails are undefined for constant features in the real reference data
        numerical_features = [
            c
            for c in real.columns
            if c not in discrete_features and real[c].nunique() > 1
        ]
        sides = [("lower", q) for q in self.lower_q] + [("upper", q) for q in self.upper_q]
        column_args = ((real[col], syn[col], sides) for col in numerical_features)
        column_scores = _map_with_threads(
            self._score_column, column_args, self.n_jobs, len(numerical_features)
        )

        result = {}
        for _, q in sides:
            for name in ("mass", "quantiles", "wsd"):
                key = f"{name}_q{q}"
                values = [scores.get(key, np.nan) for scores in column_scores]
                result[f"{key}.features"] = values
                result[f"{key}.mean"] = float(np.mean(values)) if values else np.nan
                result[f"{key}.median"] = float(np.median(values)) if values else np.nan
        categorical_features = [c for c in real.columns if c in discrete_features]
        result.update(
            self._categorical_tail_scores(
                real[categorical_features], syn[categorical_features]
            )
        )
        return result

    def _categorical_tail_scores(self, rd: pd.DataFrame, sd: pd.DataFrame) -> dict:
        """Per-feature mass, tvd and jsd of the tail of categorical features.

        The tail of a feature holds the categories with frequency <= cat_q in
        rd, the real reference (training or test) data. sd is the synthetic
        data it is compared to. mass is the absolute difference between the
        real and synthetic share of rows in the tail. For tvd and jsd, both
        distributions are renormalized to the tail; if sd contains no tail
        category, both are 1. mass needs at least one tail category, tvd and
        jsd at least two. Otherwise the scores are NaN, which keeps the lists
        aligned with rd's columns, and are excluded from the summaries.

        Returns:
            dict: Per-feature scores and tail sizes in rd's column order, and
            for each score the mean, median and number of features over which
            it is defined.
        """
        scores = {"mass": [], "tvd": [], "jsd": []}
        tail_sizes = []
        for col in rd.columns:
            p = rd[col].value_counts(normalize=True, dropna=False)
            p = p[p > 0]  # unused levels of pandas categorical dtypes
            s = sd[col].value_counts(normalize=True, dropna=False)
            tail = p.index[p.to_numpy() <= self.cat_q]
            tail_sizes.append(len(tail))

            mass_score, tvd_score, jsd_score = np.nan, np.nan, np.nan
            if len(tail) >= 1:
                p_tail = p.reindex(tail).to_numpy(dtype=float)
                s_tail = s.reindex(tail, fill_value=0.0).to_numpy(dtype=float)
                mass_score = abs(p_tail.sum() - s_tail.sum())
            if len(tail) >= 2:
                if s_tail.sum() > 0:
                    p_tail = p_tail / p_tail.sum()
                    s_tail = s_tail / s_tail.sum()
                    tvd_score = tvd(p_tail, s_tail)
                    jsd_score = js_robust(p_tail, s_tail)
                else:
                    # the generator dropped the entire tail: maximal distance
                    tvd_score, jsd_score = 1.0, 1.0
            scores["mass"].append(float(mass_score))
            scores["tvd"].append(float(tvd_score))
            scores["jsd"].append(float(jsd_score))

        result = {}
        for score, values in scores.items():
            eligible = [v for v in values if not np.isnan(v)]
            result[f"cat.{score}.features"] = values
            result[f"cat.{score}.mean"] = float(np.mean(eligible)) if eligible else np.nan
            result[f"cat.{score}.median"] = (
                float(np.median(eligible)) if eligible else np.nan
            )
            result[f"cat.{score}.n_features"] = len(eligible)
        result["cat.tail_size.features"] = tail_sizes
        return result

    @staticmethod
    def _score_column(real: pd.Series, syn: pd.Series, sides: list) -> dict:
        s = np.sort(syn.dropna().to_numpy(dtype=float))
        if s.size == 0:
            return {}

        r = np.sort(real.dropna().to_numpy(dtype=float))
        scale = r.std()
        scores = {}
        for side, q in sides:
            cut = np.quantile(r, q)
            syn_cut = np.quantile(s, q)
            # Mass uses the real cutoff. Wasserstein uses each dataset's own cutoff.
            if side == "lower":
                r_n = np.searchsorted(r, cut, side="right")
                s_n = np.searchsorted(s, cut, side="right")
                s_own_n = np.searchsorted(s, syn_cut, side="right")
                r_ex = cut - r[:r_n]
                s_ex = syn_cut - s[:s_own_n]
            else:
                r_n = len(r) - np.searchsorted(r, cut, side="left")
                s_n = len(s) - np.searchsorted(s, cut, side="left")
                s_own_n = len(s) - np.searchsorted(s, syn_cut, side="left")
                r_ex = r[len(r) - r_n:] - cut
                s_ex = s[len(s) - s_own_n:] - syn_cut

            scores[f"mass_q{q}"] = float(abs(r_n / len(r) - s_n / len(s)))
            scores[f"quantiles_q{q}"] = float(abs(cut - syn_cut) / scale)
            scores[f"wsd_q{q}"] = float(wasserstein_distance(s_ex, r_ex) / scale)
        return scores


class Correlations(BaseMetric):
    """Pairwise correlation matrix difference between real and synthetic data.

    Builds a full correlation matrix for both real and synthetic data and
    returns the L2 norm of their absolute difference. Correlation type is
    chosen automatically per feature pair: Spearman/Pearson for
    numerical-numerical, Cramer's V for categorical-categorical, and the
    correlation ratio (eta-squared) for mixed pairs.

    Lower scores indicate better preservation of feature dependencies.

    Args:
        numerical_correlation (str): Correlation method for numerical-numerical pairs.
            One of "spearman" or "pearson". Default: "pearson".
        img_save_path (str, optional): Directory where correlation matrix plots
            will be saved. If a file path is provided, its basename is used as a
            prefix. Default: None.
        file_format (str): Image file format passed to matplotlib. Default: "png".
        random_state (int): Random seed for reproducibility. Default: 0.

    Outputs:
        "correlations.<split>.l2" and optional
        "correlations.<split>.img_paths".

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import Correlations
        >>>
        >>> # Prepare data
        >>> X_train = pd.DataFrame(...)
        >>> X_test = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> # Create metric
        >>> metric = Correlations(
        ...     numerical_correlation="spearman",
        ...     img_save_path="results/correlations",
        ... )
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(X=X_train, X_syn=X_syn, discrete_features=discrete_features)
        >>> results_with_test = metric.evaluate(
        ...     X=X_train, X_syn=X_syn, X_test=X_test, discrete_features=discrete_features
        ... )
    """

    name = "correlations"

    def __init__(
        self,
        numerical_correlation: str = "pearson",
        img_save_path: str = None,
        file_format: str = "png",
        random_state: int = 0,
    ):
        super().__init__(random_state=random_state)
        self.numerical_correlation = numerical_correlation.lower()
        if self.numerical_correlation not in {"pearson", "spearman"}:
            raise ValueError('numerical_correlation must be "pearson" or "spearman"')
        self.img_save_path = img_save_path
        self.file_format = file_format.lower().lstrip(".")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        self.discrete_features = discrete_features
        result = {}
        splits = [("train", X, X_syn)]
        if X_test is not None:
            splits.append(("test", X_test, X_syn))

        for split, real, syn in splits:
            scores = self._evaluate_split(real, syn, split)
            result.update({f"{self.name}.{split}.{k}": v for k, v in scores.items()})
        return result

    def _evaluate_split(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        split: str,
    ) -> dict:
        rd = real.copy()
        sd = syn[real.columns].copy()

        cols = rd.columns.tolist()
        n = len(cols)

        C_rd = np.zeros((n, n))
        C_sd = np.zeros((n, n))

        for i, ci in enumerate(cols):
            for j, cj in enumerate(cols):
                if j < i:
                    C_rd[i, j] = C_rd[j, i]
                    C_sd[i, j] = C_sd[j, i]
                    continue
                if i == j:
                    C_rd[i, j] = 1.0
                    C_sd[i, j] = 1.0
                    continue

                corr_type = self._get_corr_type(ci, cj)

                C_rd[i, j] = self._get_corr(rd[ci], rd[cj], corr_type)
                C_sd[i, j] = self._get_corr(sd[ci], sd[cj], corr_type)

        diff = np.abs(C_rd - C_sd)
        score = l2_distance(diff)

        result = {
            "l2": score,
        }

        if self.img_save_path:
            result["img_paths"] = self._save_corr_plots(C_rd, C_sd, diff, cols, split)

        return result

    # ---------- helpers ----------

    def _get_corr_type(self, c1: str, c2: str) -> str:
        d1 = c1 in self.discrete_features
        d2 = c2 in self.discrete_features
        if not d1 and not d2:
            return "numerical"
        if d1 and d2:
            return "categorical"
        return "mixed"

    def _get_corr(self, s1: pd.Series, s2: pd.Series, corr_type: str) -> float:
        if corr_type == "numerical":
            return self._num_corr(s1, s2)
        elif corr_type == "categorical":
            return self._cat_corr(s1, s2)
        elif corr_type == "mixed":
            # correlation ratio: categorical explains numerical
            if s1.name in self.discrete_features:
                return self._mixed_corr(s1, s2)
            else:
                return self._mixed_corr(s2, s1)
        else:
            raise ValueError(f"Invalid corr_type: {corr_type}")

    def _num_corr(self, s1: pd.Series, s2: pd.Series) -> float:
        data = pd.concat([s1, s2], axis=1).dropna()
        if (
            len(data) < 2
            or data.iloc[:, 0].nunique() <= 1
            or data.iloc[:, 1].nunique() <= 1
        ):
            return 0.0

        if self.numerical_correlation == "spearman":
            corr = spearmanr(data.iloc[:, 0], data.iloc[:, 1]).statistic
        elif self.numerical_correlation == "pearson":
            corr = pearsonr(data.iloc[:, 0], data.iloc[:, 1]).statistic
        else:
            raise ValueError(
                f"Invalid numerical correlation: {self.numerical_correlation}"
            )
        return float(corr) if np.isfinite(corr) else 0.0

    def _cat_corr(self, s1: pd.Series, s2: pd.Series) -> float:
        ct = pd.crosstab(s1, s2)
        if ct.size == 0:
            return 0.0
        chi2 = chi2_contingency(ct, correction=False)[0]
        n = ct.values.sum()
        r, k = ct.shape
        denom = n * (min(r - 1, k - 1))
        if denom == 0:
            return 0.0
        return float(np.sqrt(chi2 / denom))

    def _mixed_corr(self, cat: pd.Series, num: pd.Series) -> float:
        """
        η^2 = Var(E[X|Y]) / Var(X)
        """
        x = num.to_numpy()
        y = cat.to_numpy()

        if np.var(x) == 0:
            return 0.0

        df = pd.DataFrame({"x": x, "y": y})
        means = df.groupby("y")["x"].mean()
        counts = df.groupby("y")["x"].count()

        grand_mean = x.mean()
        num = np.sum(counts * (means - grand_mean) ** 2)
        den = np.sum((x - grand_mean) ** 2)

        if den == 0:
            return 0.0
        return float(num / den)

    def _save_corr_plots(
        self,
        C_rd: np.ndarray,
        C_sd: np.ndarray,
        diff: np.ndarray,
        cols: list,
        split: str,
    ) -> list:
        save_dir, prefix, file_format = self._resolve_img_save_path()
        os.makedirs(save_dir, exist_ok=True)

        path = os.path.join(save_dir, f"{prefix}{split}_matrices.{file_format}")

        self._plot_corr_matrices(C_rd, C_sd, diff, cols, path)

        return [os.path.abspath(path)]

    def _resolve_img_save_path(self) -> tuple[str, str, str]:
        path = os.fspath(self.img_save_path)
        root, ext = os.path.splitext(path)

        if ext:
            save_dir = os.path.dirname(path) or "."
            prefix = f"{os.path.basename(root)}_"
            file_format = ext.lstrip(".")
        else:
            save_dir = path
            prefix = "correlations_"
            file_format = self.file_format

        return save_dir, prefix, file_format

    def _plot_corr_matrices(
        self,
        C_rd: np.ndarray,
        C_sd: np.ndarray,
        diff: np.ndarray,
        cols: list,
        path: str,
    ):
        fig, axes = plt.subplots(
            1, 3, figsize=self._heatmap_figsize(cols, 3), constrained_layout=True
        )
        for i, (ax, matrix, title) in enumerate(
            zip(axes[:2], [C_rd, C_sd], ["Real", "Synthetic"])
        ):
            sns.heatmap(
                matrix,
                ax=ax,
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                center=0,
                square=True,
                xticklabels=cols,
                yticklabels=cols if i == 0 else False,
                cbar=False,
            )
            ax.set_title(title)
            self._format_heatmap_axis(ax)

        sns.heatmap(
            diff,
            ax=axes[2],
            cmap="viridis",
            vmin=0,
            square=True,
            xticklabels=cols,
            yticklabels=False,
            cbar=False,
        )
        axes[2].set_title("Absolute Difference")
        self._format_heatmap_axis(axes[2])

        fig.colorbar(
            axes[1].collections[0],
            ax=axes[:2].tolist(),
            shrink=0.8,
            ticks=np.linspace(-1, 1, 5),
        )
        fig.colorbar(axes[2].collections[0], ax=axes[2], shrink=0.8)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _heatmap_figsize(self, cols: list, n_panels: int) -> tuple[float, float]:
        size = max(5.0, min(18.0, 0.45 * len(cols) + 2.5))
        return (size * n_panels, size)

    def _format_heatmap_axis(self, ax):
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")


class ARM(BaseMetric):
    """Association Rule Mining preservation using Apriori.

    Mines association rules in the real training data and synthetic data, then
    compares exact rule matches. Rules are represented as ``antecedent ->
    consequent`` over tabular ``column=value`` items. Numerical columns are
    discretized into equal-width bins fitted on the real training data before
    mining.

    Higher precision and recall indicate better preservation of association
    rules found in the real data.

    Args:
        min_support (float or int): Minimum itemset support for Apriori. Floats
            in (0, 1] are interpreted as a fraction of rows; integers are
            interpreted as absolute row counts. Default: 0.1.
        min_confidence (float): Minimum confidence for generated rules. Default: 0.8.
        n_bins_numerical (int): Number of equal-width bins for numerical features.
            Must be >= 2. Default: 5.
        max_itemset_size (int): Maximum frequent itemset size mined by Apriori.
            Must be >= 2. Default: 2.
        print_rule_differences (bool): Whether to print missed and hallucinated
            rules after evaluation. Default: True.
        max_rules_to_print (int or None): Maximum number of missed and
            hallucinated rules to print per category. None prints all. Default: 25.
        random_state (int): Random seed for reproducibility. Default: 0.

    Outputs:
        "arm.precision", "arm.recall", "arm.n_rules_real", and
        "arm.n_rules_syn".

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import ARM
        >>>
        >>> X_real = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> metric = ARM(
        ...     min_support=0.05,
        ...     min_confidence=0.7,
        ... )
        >>>
        >>> results = metric.evaluate(X_real, X_syn, discrete_features=discrete_features)
    """

    name = "arm"

    def __init__(
        self,
        min_support=0.1,
        min_confidence: float = 0.8,
        n_bins_numerical: int = 5,
        max_itemset_size: int = 2,
        print_rule_differences: bool = True,
        max_rules_to_print: int = 25,
        random_state: int = 0,
    ):
        super().__init__(random_state=random_state)
        self.min_support = min_support
        self.min_confidence = float(min_confidence)
        self.n_bins_numerical = int(n_bins_numerical)
        self.max_itemset_size = int(max_itemset_size)
        self.print_rule_differences = bool(print_rule_differences)
        self.max_rules_to_print = max_rules_to_print

        if isinstance(self.min_support, float) and not (0.0 < self.min_support <= 1.0):
            raise ValueError("min_support as a float must be in (0, 1]")
        if isinstance(self.min_support, int) and self.min_support < 1:
            raise ValueError("min_support as an int must be >= 1")
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError("min_confidence must be in [0, 1]")
        if self.n_bins_numerical < 2:
            raise ValueError("n_bins_numerical must be >= 2")
        if self.max_itemset_size < 2:
            raise ValueError("max_itemset_size must be >= 2")
        if self.max_rules_to_print is not None and self.max_rules_to_print < 1:
            raise ValueError("max_rules_to_print must be >= 1 or None")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        self.discrete_features = discrete_features
        rd, sd = self._prepare_data(X, X_syn)
        real_rules = self._mine_rules(rd)
        syn_rules = self._mine_rules(sd)

        shared_rules = real_rules.intersection(syn_rules)
        precision = len(shared_rules) / len(syn_rules) if syn_rules else np.nan
        recall = len(shared_rules) / len(real_rules) if real_rules else np.nan

        missed_rules = real_rules - syn_rules
        hallucinated_rules = syn_rules - real_rules
        if self.print_rule_differences:
            self._print_rule_differences(missed_rules, hallucinated_rules)

        return {
            f"{self.name}.precision": float(precision),
            f"{self.name}.recall": float(recall),
            f"{self.name}.n_rules_real": int(len(real_rules)),
            f"{self.name}.n_rules_syn": int(len(syn_rules)),
        }

    def _prepare_data(
        self, X_train: pd.DataFrame, X_syn: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        rd = X_train.copy()
        sd = X_syn.copy()

        numerical_features = [c for c in rd.columns if c not in self.discrete_features]
        if numerical_features:
            n_bins = min(len(rd), self.n_bins_numerical)
            if n_bins >= 2:
                rd, sd = bin_numerical_columns(
                    rd,
                    sd,
                    numerical_features,
                    n_bins,
                    random_state=self.random_state,
                )
            else:
                rd[numerical_features] = 0
                sd[numerical_features] = 0

        for col in rd.columns:
            rd[col] = self._canonicalize_column(rd[col], col in numerical_features)
            sd[col] = self._canonicalize_column(sd[col], col in numerical_features)

        return rd, sd

    def _canonicalize_column(self, s: pd.Series, is_numerical: bool) -> pd.Series:
        values = s.astype("object").where(s.notna(), "__nan__")
        if is_numerical:
            return values.map(
                lambda x: "__nan__" if x == "__nan__" else f"bin_{int(x)}"
            )
        return values.map(str)

    def _mine_rules(self, X: pd.DataFrame) -> set:
        transactions = self._to_transactions(X)
        itemset_support = self._apriori(transactions)
        rules = set()

        for itemset, itemset_count in itemset_support.items():
            if len(itemset) < 2:
                continue

            items = sorted(itemset)
            for antecedent_size in range(1, len(items)):
                for antecedent in combinations(items, antecedent_size):
                    antecedent = frozenset(antecedent)
                    consequent = itemset - antecedent
                    antecedent_count = itemset_support.get(antecedent, 0)
                    if antecedent_count == 0:
                        continue

                    confidence = itemset_count / antecedent_count
                    if confidence >= self.min_confidence:
                        rules.add(
                            (tuple(sorted(antecedent)), tuple(sorted(consequent)))
                        )

        return rules

    def _print_rule_differences(
        self,
        missed_rules: set,
        hallucinated_rules: set,
    ):
        print(f"[arm] Missed rules (real only): {len(missed_rules)}")
        self._print_rules(missed_rules)
        print(f"[arm] Hallucinated rules (synthetic only): {len(hallucinated_rules)}")
        self._print_rules(hallucinated_rules)

    def _print_rules(self, rules: set):
        sorted_rules = self._sort_rules(rules)
        if self.max_rules_to_print is not None:
            rules_to_print = sorted_rules[: self.max_rules_to_print]
        else:
            rules_to_print = sorted_rules

        for rule in rules_to_print:
            print(f"[arm]   {self._format_rule(rule)}")

        n_hidden = len(sorted_rules) - len(rules_to_print)
        if n_hidden > 0:
            print(f"[arm]   ... {n_hidden} more")

    def _sort_rules(self, rules: set) -> list:
        return sorted(rules, key=self._format_rule)

    def _format_rule(self, rule: tuple) -> str:
        antecedent, consequent = rule
        lhs = " AND ".join(self._format_item(item) for item in antecedent)
        rhs = " AND ".join(self._format_item(item) for item in consequent)
        return f"{lhs} -> {rhs}"

    def _format_item(self, item: tuple) -> str:
        col, value = item
        return f"{col}={value}"

    def _to_transactions(self, X: pd.DataFrame) -> list[frozenset]:
        transactions = []
        for _, row in X.iterrows():
            transaction = frozenset((col, row[col]) for col in X.columns)
            transactions.append(transaction)
        return transactions

    def _apriori(self, transactions: list[frozenset]) -> dict:
        min_count = self._min_support_count(len(transactions))
        item_counts = Counter()
        for transaction in transactions:
            item_counts.update(frozenset([item]) for item in transaction)

        frequent_level = {
            itemset: count
            for itemset, count in item_counts.items()
            if count >= min_count
        }
        frequent_itemsets = dict(frequent_level)

        k = 2
        while frequent_level and k <= self.max_itemset_size:
            candidates = self._generate_candidates(set(frequent_level.keys()), k)
            candidate_counts = Counter()
            for transaction in transactions:
                for candidate in candidates:
                    if candidate.issubset(transaction):
                        candidate_counts[candidate] += 1

            frequent_level = {
                itemset: count
                for itemset, count in candidate_counts.items()
                if count >= min_count
            }
            frequent_itemsets.update(frequent_level)
            k += 1

        return frequent_itemsets

    def _generate_candidates(self, previous_level: set, k: int) -> set:
        candidates = set()
        previous_list = sorted(previous_level, key=lambda x: tuple(sorted(x)))
        for i, itemset_a in enumerate(previous_list):
            for itemset_b in previous_list[i + 1 :]:
                candidate = itemset_a | itemset_b
                if len(candidate) != k:
                    continue
                if all(
                    frozenset(subset) in previous_level
                    for subset in combinations(candidate, k - 1)
                ):
                    candidates.add(candidate)
        return candidates

    def _min_support_count(self, n_rows: int) -> int:
        if isinstance(self.min_support, float):
            return max(1, ceil(self.min_support * n_rows))
        return int(self.min_support)


class NMI(BaseMetric):
    """Pairwise normalized mutual information preservation.

    Paper: "A Sobering Look at Tabular Data Generation via Probabilistic Circuits" by Scassola et al. (2026).

    Computes normalized mutual information (NMI) for every feature pair in the
    real and synthetic data, then returns weighted and unweighted averages of
    the per-pair preservation score ``1 - abs(NMI_real - NMI_synthetic)``. Each pair is
    weighted by ``abs(NMI_real + NMI_synthetic)`` and weights are normalized to
    sum to 1.

    Numerical features are discretized into quantile bins by default before computing
    NMI. Higher scores indicate better preservation of feature dependencies.

    Args:
        n_bins_numerical (int): Number of bins used when discretizing
            numerical features. Must be >= 2. Default: 20.
        bin_strategy (str): "uniform" or "quantile" (KBinsDiscretizer), or
            "atom_quantile" (point masses get their own bins, the rest is
            quantile-binned; see ``bin_numerical_columns``). Default: "quantile".
        random_state (int): Random seed for reproducibility. Default: 0.
        n_jobs (int): Number of joblib workers for scoring feature pairs. The
            default of 1 runs serially. Negative values follow joblib
            conventions. The worker count is capped at the number of features
            with pairs to score.

    Outputs:
        "nmi.<split>.weighted" and "nmi.<split>.unweighted".

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import NMI
        >>>
        >>> # Prepare data
        >>> X_train = pd.DataFrame(...)
        >>> X_test = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>> discrete_features = ["category_col"]
        >>>
        >>> # Create metric
        >>> metric = NMI()
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(X=X_train, X_syn=X_syn, discrete_features=discrete_features)
        >>> results_with_test = metric.evaluate(
        ...     X=X_train, X_syn=X_syn, X_test=X_test, discrete_features=discrete_features
        ... )
    """

    name = "nmi"

    def __init__(
        self,
        n_bins_numerical: int = 20,
        random_state: int = 0,
        n_jobs: int = 1,
        bin_strategy: str = "quantile",
    ):
        super().__init__(random_state=random_state)
        self.bin_strategy = bin_strategy
        self.n_bins_numerical = int(n_bins_numerical)
        if self.n_bins_numerical < 2:
            raise ValueError("n_bins_numerical must be >= 2")
        self.n_jobs = n_jobs
        if self.n_jobs == 0:
            raise ValueError("n_jobs must be nonzero")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        result = {}
        splits = [("train", X, X_syn)]
        if X_test is not None:
            splits.append(("test", X_test, X_syn))

        for split, real, syn in splits:
            scores = self._evaluate_split(real, syn, X, discrete_features)
            result.update({f"{self.name}.{split}.{k}": v for k, v in scores.items()})
        return result

    def _evaluate_split(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        bin_reference: pd.DataFrame,
        discrete_features: list,
    ) -> dict:
        n_features = len(real.columns)
        if n_features < 2:
            return {"weighted": np.nan, "unweighted": np.nan}

        rd, sd = self._encode_split(real, syn, bin_reference, discrete_features)
        n_groups = n_features - 1
        group_args = ((i, rd, sd) for i in range(n_groups))
        scores, weights = np.concatenate(
            _map_with_threads(self._score_pairs, group_args, self.n_jobs, n_groups),
            axis=1,
        )
        unweighted = float(np.mean(scores))
        weight_sum = weights.sum()
        if weight_sum == 0.0:
            weighted = unweighted
        else:
            weighted = float(np.sum((weights / weight_sum) * scores))

        return {"weighted": weighted, "unweighted": unweighted}

    def _encode_split(
        self,
        real: pd.DataFrame,
        syn: pd.DataFrame,
        bin_reference: pd.DataFrame,
        discrete_features: list,
    ):
        numerical_features = [c for c in real.columns if c not in discrete_features]
        if numerical_features:
            real, syn = bin_numerical_columns(
                real,
                syn,
                numerical_features,
                min(len(bin_reference), self.n_bins_numerical),
                fit_data=bin_reference,
                random_state=self.random_state,
                bin_strategy=self.bin_strategy,
            )

        return self._encode_columns(real), self._encode_columns(syn)

    def _encode_columns(self, data: pd.DataFrame) -> list[tuple[np.ndarray, float]]:
        codes = (self._to_codes(data[col]) for col in data.columns)
        return [(column, self._entropy(column)) for column in codes]

    def _score_pairs(
        self,
        i: int,
        real: list[tuple[np.ndarray, float]],
        syn: list[tuple[np.ndarray, float]],
    ) -> np.ndarray:
        result = np.empty((2, len(real) - i - 1))
        scores, weights = result
        for offset, j in enumerate(range(i + 1, len(real))):
            nmi_real = self._nmi(real[i], real[j])
            nmi_syn = self._nmi(syn[i], syn[j])
            scores[offset] = 1.0 - abs(nmi_real - nmi_syn)
            weights[offset] = abs(nmi_real + nmi_syn)
        return result

    @staticmethod
    def _nmi(first: tuple[np.ndarray, float], second: tuple[np.ndarray, float]) -> float:
        x, h_x = first
        y, h_y = second
        denom = np.sqrt(h_x * h_y)
        if denom == 0.0:
            return 0.0

        return float(mutual_info_score(x, y) / denom)

    def _to_codes(self, s: pd.Series) -> np.ndarray:
        labels = s.astype("object").where(s.notna(), "__nan__")
        return pd.Categorical(labels).codes

    def _entropy(self, x: np.ndarray) -> float:
        counts = np.bincount(x[x >= 0])
        total = counts.sum()
        if total == 0:
            return 0.0
        p = counts / total
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())


class DomainConstraint(BaseMetric):
    """Evaluate structured constraints on real, synthetic and optional test data.

    Args:
        constraint_list (list[dict]): Rules with an "lhs" list of conditions and
            one "rhs" condition. Each condition is [column, operator, value];
            supported operators are ==, !=, <, <=, >, >=, isna. An empty lhs applies
            the rhs to all rows. Values are native constants or {"column": name}
            for column comparisons. [column, "isna", None] matches missing
            values. None with == denotes an equality wildcard: lhs
            wildcards define groups; with a wildcard rhs, each group must
            follow its most frequent RHS value in the training data X.
        random_state (int): Random seed for reproducibility. Default: 0.

    Outputs:
        Per-constraint ``confidence``, ``lhs_support``, ``lhs_coverage`` and
        ``n_violations`` for each supplied dataset. Confidence is the fraction
        of evaluated LHS rows satisfying the RHS; it is NaN when no rows can
        be evaluated. Coverage is LHS support divided by the dataset's row
        count. Wildcard RHS mappings are learned once from X and used for
        all datasets, including X_test. Ties use the first pandas mode.
        Missing values participate in wildcard groups and RHS modes.
        ``known_lhs_coverage`` is the fraction of applicable rows whose LHS
        values occur in training. Unseen LHS values are excluded from both
        confidence and violation counts, but included in LHS support.
        ``domainconstraint.<dataset>.<score>.constraints`` contains a list of
        scores in constraint_list order, including duplicate rules. Dataset
        names are ``real``, ``syn`` and, when supplied, ``test``. Each list has
        matching ``.mean`` and ``.median`` summaries over defined scores.
        Undefined confidence values and known_lhs_coverage for rules without
        a wildcard RHS are NaN; summaries exclude NaN and are NaN when no
        scores are defined. Retain the input list to interpret list positions.

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import DomainConstraint
        >>> from synthyverse.evaluation.eval import TabularMetricEvaluator
        >>>
        >>> # Prepare data
        >>> X_real = pd.DataFrame(...)
        >>> X_syn = pd.DataFrame(...)
        >>>
        >>> # Define unconditional, conditional and functional constraints
        >>> constraints = [
        ...     {"lhs": [], "rhs": ["age", ">=", 18]},
        ...     {"lhs": [], "rhs": ["systolic_bp", ">", {"column": "diastolic_bp"}]},
        ...     {"lhs": [["country", "==", "DE"]], "rhs": ["currency", "==", "EUR"]},
        ...     {"lhs": [["country", "isna", None]], "rhs": ["currency", "isna", None]},
        ...     {"lhs": [["postcode", "==", None]], "rhs": ["city", "==", None]},
        ... ]
        >>>
        >>> # Create metric
        >>> metric = DomainConstraint(constraint_list=constraints)
        >>>
        >>> # Evaluate
        >>> results = metric.evaluate(
        ...     X_real, X_syn, discrete_features=["country", "currency", "postcode", "city"]
        ... )

        Load rules saved by detect_cfd.py with
        ``DomainConstraint(constraint_list=json.load(file)["rules"])``.
        Pass ``X_test=...`` and the categorical column names in
        ``discrete_features=...`` to ``evaluate`` when applicable.
    """

    name = "domainconstraint"

    def __init__(self, constraint_list: list, random_state: int = 0):
        super().__init__(random_state=random_state)
        self.constraint_list = constraint_list

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        result = {}
        for constraint in self.constraint_list:
            if any(value is None and op not in ("==", "isna") for _, op, value in constraint["lhs"] + [constraint["rhs"]]):
                raise ValueError("None requires the '==' or 'isna' operator.")
            rhs_column, rhs_op, rhs_value = constraint["rhs"]
            rhs_wildcard = rhs_op == "==" and rhs_value is None
            groups = [col for col, op, value in constraint["lhs"] if op == "==" and value is None]
            if rhs_wildcard:
                reference = self._matching_rows(X, constraint)
                reference = (
                    reference.groupby(groups, observed=True, dropna=False)[rhs_column].agg(lambda s: s.mode(dropna=False).iloc[0])
                    if groups else reference[rhs_column].mode(dropna=False)
                )
            for name, table in (("real", X), ("syn", X_syn), ("test", X_test)):
                if table is None:
                    continue
                subset = self._matching_rows(table, constraint)
                scores = {
                    "lhs_support": len(subset),
                    "lhs_coverage": len(subset) / len(table),
                    "known_lhs_coverage": np.nan,
                }
                if rhs_wildcard:
                    if groups:
                        lhs_values = subset.set_index(groups).index
                        known = lhs_values.isin(reference.index)
                        expected = reference.reindex(lhs_values[known]).to_numpy()
                    else:
                        known = np.full(len(subset), not reference.empty, dtype=bool)
                        expected = reference.iloc[0] if not reference.empty else None
                    actual = subset.loc[known, rhs_column]
                    valid = actual.eq(expected).fillna(False) | (actual.isna() & pd.isna(expected))
                    scores["known_lhs_coverage"] = float(pd.Series(known).mean())
                else:
                    valid = self._compare(subset, constraint["rhs"])
                scores["confidence"] = float(valid.mean())
                scores["n_violations"] = int((~valid).sum())
                for score, value in scores.items():
                    result.setdefault(f"{self.name}.{name}.{score}", []).append(value)

        summaries = {}
        for key, values in result.items():
            summaries[f"{key}.constraints"] = values
            summaries[f"{key}.mean"] = float(pd.Series(values).mean())
            summaries[f"{key}.median"] = float(pd.Series(values).median())
        return summaries

    def _compare(self, table, condition):
        column, op, value = condition
        if op == "isna":
            return table[column].isna()
        if isinstance(value, dict):
            value = table[value["column"]]
        method = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}[op]
        return getattr(table[column], method)(value).fillna(False)

    def _matching_rows(self, table, rule):
        matches = pd.Series(True, index=table.index)
        for condition in rule["lhs"]:
            if condition[1] != "==" or condition[2] is not None:
                matches &= self._compare(table, condition)
        return table.loc[matches]


class FeatureWisePlots(BaseMetric):
    """Save one multi-panel plot comparing real training and synthetic data.

    Numerical features are plotted as overlaid density histograms. Discrete
    features are plotted as side-by-side normalized frequency bars.

    Args:
        img_save_path (str): Directory where the feature plot file will be saved.
        bins (int): Number of bins for numerical histograms. Default: 20.
        max_categories (int): Maximum number of categorical levels to show
            before grouping the remainder into "__other__". Default: 20.
        file_format (str): Image file format passed to matplotlib. Default: "png".
        dpi (int): Saved figure resolution. Default: 150.
        random_state (int): Random seed for reproducibility. Default: 0.

    Outputs:
        Absolute path of the saved plot file under
        ``"featurewiseplots.save_dir"``.

    Example:
        >>> import pandas as pd
        >>> from synthyverse.evaluation import FeatureWisePlots
        >>>
        >>> metric = FeatureWisePlots(
        ...     img_save_path="results/featurewise_plots",
        ... )
        >>> results = metric.evaluate(X_train, X_syn, discrete_features=["category_col"])
    """

    name = "featurewiseplots"

    def __init__(
        self,
        img_save_path: str,
        bins: int = 20,
        max_categories: int = 20,
        file_format: str = "png",
        dpi: int = 150,
        random_state: int = 0,
    ):
        super().__init__(random_state=random_state)
        self.img_save_path = img_save_path
        self.bins = int(bins)
        self.max_categories = int(max_categories)
        self.file_format = file_format.lower().lstrip(".")
        self.dpi = int(dpi)

        if not self.img_save_path:
            raise ValueError("img_save_path must be a non-empty path")
        if self.bins < 1:
            raise ValueError("bins must be >= 1")
        if self.max_categories < 1:
            raise ValueError("max_categories must be >= 1")

    def _evaluate(
        self,
        X: pd.DataFrame,
        X_syn: pd.DataFrame,
        X_test: pd.DataFrame = None,
        discrete_features: list = None,
    ):
        self.discrete_features = discrete_features
        missing = [col for col in X.columns if col not in X_syn.columns]
        if missing:
            raise ValueError(f"X_syn is missing columns: {missing}")

        os.makedirs(self.img_save_path, exist_ok=True)
        cols = X.columns.tolist()

        if not cols:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.text(0.5, 0.5, "No features", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            n_cols = min(3, len(cols))
            n_rows = ceil(len(cols) / n_cols)
            fig_width = 7 * n_cols
            fig_height = 4.8 * n_rows
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(fig_width, fig_height),
                squeeze=False,
            )
            axes = axes.ravel()
            legend_handles = []
            legend_labels = []

            for ax, col in zip(axes, cols):
                self._plot_feature(ax, X, X_syn, col)
                handles, labels = self._pop_axis_legend(ax)
                for handle, label in zip(handles, labels):
                    if label not in legend_labels:
                        legend_handles.append(handle)
                        legend_labels.append(label)

            for ax in axes[len(cols) :]:
                ax.remove()

            if legend_handles:
                fig.legend(
                    legend_handles,
                    legend_labels,
                    loc="upper center",
                    ncol=len(legend_labels),
                    frameon=False,
                )

        path = self._save_figure(fig)

        return {f"{self.name}.save_dir": path}

    def _plot_feature(
        self,
        ax,
        X_train: pd.DataFrame,
        X_syn: pd.DataFrame,
        col: str,
    ):
        if self._is_categorical(col, X_train[col], X_syn[col]):
            self._plot_categorical(ax, X_train[col], X_syn[col], col)
        else:
            self._plot_numerical(ax, X_train[col], X_syn[col], col)

    def _is_categorical(
        self,
        col: str,
        real: pd.Series,
        syn: pd.Series,
    ) -> bool:
        if col in self.discrete_features:
            return True
        return not (
            pd.api.types.is_numeric_dtype(real) and pd.api.types.is_numeric_dtype(syn)
        )

    def _plot_numerical(
        self,
        ax,
        real: pd.Series,
        syn: pd.Series,
        col: str,
    ):
        plot_df = pd.concat(
            [
                pd.DataFrame({"value": real, "dataset": "Real"}),
                pd.DataFrame({"value": syn, "dataset": "Synthetic"}),
            ],
            ignore_index=True,
        ).dropna(subset=["value"])

        if len(plot_df):
            sns.histplot(
                data=plot_df,
                x="value",
                hue="dataset",
                stat="density",
                common_norm=False,
                bins=self.bins,
                kde=all(
                    values["value"].nunique() > 1
                    for _, values in plot_df.groupby("dataset")
                ),
                element="step",
                ax=ax,
            )
        else:
            ax.text(0.5, 0.5, "No non-missing values", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])

        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("Density")

    def _plot_categorical(
        self,
        ax,
        real: pd.Series,
        syn: pd.Series,
        col: str,
    ):
        real_values = self._prepare_categories(real)
        syn_values = self._prepare_categories(syn)
        order = self._category_order(real_values, syn_values)

        if len(order) > self.max_categories:
            visible = set(order[: self.max_categories - 1])
            real_values = real_values.where(real_values.isin(visible), "__other__")
            syn_values = syn_values.where(syn_values.isin(visible), "__other__")
            order = order[: self.max_categories - 1] + ["__other__"]

        plot_df = pd.concat(
            [
                self._category_proportions(real_values, "Real", order),
                self._category_proportions(syn_values, "Synthetic", order),
            ],
            ignore_index=True,
        )

        sns.barplot(
            data=plot_df,
            x="value",
            y="proportion",
            hue="dataset",
            order=order,
            ax=ax,
        )
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("Proportion")
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")

    def _prepare_categories(self, values: pd.Series) -> pd.Series:
        return values.astype("object").where(values.notna(), "__nan__").map(str)

    def _category_order(self, real: pd.Series, syn: pd.Series) -> list:
        counts = pd.concat([real, syn], ignore_index=True).value_counts(dropna=False)
        return counts.index.astype(str).tolist()

    def _category_proportions(
        self,
        values: pd.Series,
        dataset: str,
        order: list,
    ) -> pd.DataFrame:
        proportions = values.value_counts(normalize=True, dropna=False)
        proportions = proportions.reindex(order, fill_value=0.0)
        return pd.DataFrame(
            {
                "value": proportions.index.astype(str),
                "proportion": proportions.to_numpy(dtype=float),
                "dataset": dataset,
            }
        )

    def _pop_axis_legend(self, ax) -> tuple[list, list]:
        legend = ax.get_legend()
        if legend is None:
            return [], []

        handles = getattr(legend, "legend_handles", None)
        if handles is None:
            handles = getattr(legend, "legendHandles", [])
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        return list(handles), labels

    def _save_figure(self, fig) -> str:
        path = os.path.join(self.img_save_path, f"featurewiseplots.{self.file_format}")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return os.path.abspath(path)
