"""
Implementation of Shapley Additive Global Importance (SAGE) values for feature
importance. It measures importance by a weighted average of value functions
over all possible subsets of features (approximated via Monte Carlo sampling).
The value function is defined as the loss increase when the features of
interest is removed from the subset.
"""

import numbers
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import check_is_fitted
from tqdm import tqdm

from hidimstat._utils.utils import (
    check_loss_method_parameter,
    check_random_state,
    check_scoring,
    get_array_cols,
)
from hidimstat.base_variable_importance import (
    BaseVariableImportance,
    GroupVariableImportanceMixin,
)


def _sage_value_function(
    estimator,
    X,
    y,
    subset,
    scoring,
    n_permutations,
    imputation="marginal",
    random_state=None,
):
    """
    Compute the SAGE value function for a given subset of features. The
    complement of the subset is sampled according to the specified imputation
    strategy. Then the loss is computed for the perturbed data.
    """
    rng = check_random_state(random_state)

    if imputation != "marginal":
        raise NotImplementedError(
            "Only marginal imputation is currently implemented for SAGE values."
        )

    # Sample the complement of the subset according to the marginal distribution
    _n_samples, n_features = X.shape
    complement = np.setdiff1d(np.arange(n_features), subset)
    X_sampled = np.tile(
        X, (n_permutations, 1, 1)
    )  # (n_permutations, n_samples, n_features)
    for perm_idx in range(n_permutations):
        for col in complement:
            X_col = get_array_cols(X, col)
            X_sampled[perm_idx, :, col] = rng.permutation(X_col).reshape(
                -1,
            )
    scores = np.array(
        [scoring(estimator, X_sampled[i], y) for i in range(n_permutations)]
    )
    return subset, np.mean(scores)


def _sample_feature_subsets(n_features, j, n_subsets, random_state=None):
    r"""
    Helper function to sample random subsets S in {0..p-1} \ {feature_idx} for
    Shapley estimation. Each subset size k is sampled uniformly. Then, for a
    given size k, there are comb(p-1, k) subsets of size k from which we sample
    uniformly. This Monte Carlo sampling procedure accounts for the reweighting
    terms in the Shapley formula.
    """
    minus_j = np.delete(np.arange(n_features), j)

    rng = check_random_state(random_state)
    subsets = [
        np.sort(rng.choice(minus_j, size=k, replace=False))
        for k in rng.integers(0, len(minus_j) + 1, size=n_subsets)
    ]
    return subsets


class SAGE(GroupVariableImportanceMixin, BaseVariableImportance):
    """
    Shapley Additive Global Importance (SAGE) values for feature importance.

    This method is presented in :footcite:t:`Covert2020`.
    Read more in the :ref:`User Guide <shapley_additive_global_explanation>`.

    Parameters
    ----------
    estimator : object
        The fitted model for which to compute the SAGE values.
    scoring : srt, callable
        Strategy to evaluate the performance of the estimator to compute
        importance scores. Based on :func:`sklearn.metrics.check_scoring`.
    method : str, default="predict"
        The method of the estimator to use for predictions.

        .. deprecated:: 0.5.0
            Will be removed in 0.6.0. Please use parameter 'scoring' instead.
    loss : callable, default=mean_squared_error
        The loss function to use for computing the SAGE values.

        .. deprecated:: 0.5.0
            Will be removed in 0.6.0. Please use parameter 'scoring' instead.
    imputation : str, default="marginal"
        The imputation strategy to use for sampling the complement of the
        subset. Currently, only "marginal" is implemented.
    n_subsets : int, default=100
        The number of subsets to sample for estimating the SAGE values, for
        each feature.
    n_permutations : int, default=50
        The number of samples to draw using the `imputation` strategy for each
        subset (the samples are drawn from the complement of the subset).
    feature_groups : dict, optional
        Group of features for which to compute the importance. Default is None,
        which means that the importance of each individual feature will be
        computed.
    random_state : int or RandomState, optional
        Random state for reproducibility. Default is None.
    n_jobs : int, default=1
        The number of parallel jobs to run for computing the SAGE values.

    Attributes
    ----------
    importances_ : array-like of shape (n_features,), default=None
        The computed importance scores for each feature.
    pvalues_ : array-like of shape (n_features,), default=None
        The computed p-values for each feature.
    n_feature_groups_ : int
        Number of feature groups.

    Methods
    -------
    fit(X, y)
        Fit the importance estimators on each fold of the cross-validation.

    importance(X, y)
        Compute the importance scores using cross-validation.

    fit_importance(X, y)
        Fits the model to the data and computes feature importance scores.
        Convenience method that combines fit() and importance() into a single call.

    Notes
    -----

    .. versionadded:: 0.4.0

    For all feature selection methods, please check the documentation of
    `hidimstat.BaseVariableImportance`.
    """

    def __init__(
        self,
        estimator,
        scoring="mean_squared_error",
        method=None,
        loss=None,
        imputation="marginal",
        n_subsets=50,
        n_permutations=50,
        feature_groups=None,
        random_state=None,
        n_jobs=1,
    ):
        super().__init__(feature_groups=feature_groups)
        BaseVariableImportance.__init__(self)
        self.estimator = estimator
        self.scoring = scoring
        self.method = method
        self.loss = loss
        self.imputation = imputation
        self.n_subsets = n_subsets
        self.n_permutations = n_permutations
        self.random_state = random_state
        self.n_jobs = n_jobs

        warnings.warn(
            "The parameter 'estimator' will default to"
            "sklearn.linear_model.LassoCV in v0.6.0",
            DeprecationWarning,
            stacklevel=2,
        )

    def _check_fit_attributes(self):
        """
        Check attributes needed during fitting of the estimator.
        """
        super()._check_fit_attributes()
        BaseVariableImportance._check_fit_attributes(self)

        if not isinstance(self.n_subsets, numbers.Number):
            raise TypeError("'n_subsets' needs to be an int.")
        elif self.n_subsets <= 0:
            raise ValueError("'n_subsets' needs to be strictly positive.")

        if self.imputation != "marginal":
            raise NotImplementedError(
                "Only marginal imputation is currently implemented for SAGE "
                "values."
            )

    def fit(self, X, y=None):
        self._check_fit_attributes()
        self.estimator_ = self._initial_fit(self.estimator, X, y)
        super().fit(X, y)
        return self

    def importance(self, X, y):
        check_is_fitted(self)
        rng = check_random_state(self.random_state)
        self._check_compatibility(X)
        self.scoring = check_loss_method_parameter(
            scoring=self.scoring, method=self.method, loss=self.loss
        )
        self.scoring = check_scoring(
            estimator=self.estimator_, scoring=self.scoring
        )

        # 1. Sample all subsets, create a dictionary mapping between subsets
        # and corresponding SAGE value function to avoid redundant computation.

        # For each feature, list of tuples (S, S U {j})
        self.sum_terms_ = {j: [] for j in range(self.n_feature_groups_)}
        # dictionary to store computed SAGE values for subsets
        self.subset_value_map_ = {}
        # subset of features without j
        self.subset_map_ = {}
        for j in range(self.n_feature_groups_):
            group_ids = self._feature_groups_ids_[j]
            subsets = _sample_feature_subsets(
                X.shape[1], group_ids, self.n_subsets, random_state=rng
            )
            for sub in subsets:
                S_key = tuple(sub)
                self.subset_value_map_[S_key] = None
                S_j = np.sort(np.union1d(sub, group_ids))
                S_j_key = tuple(S_j)
                self.subset_value_map_[S_j_key] = None
                self.sum_terms_[j].append((S_key, S_j_key))
                self.subset_map_[S_key] = sub
                self.subset_map_[S_j_key] = S_j

        # 2. Compute SAGE values for all unique subsets
        sage_val_res = Parallel(n_jobs=self.n_jobs)(
            delayed(_sage_value_function)(
                self.estimator_,
                X,
                y,
                subset=self.subset_map_[subset_key],
                scoring=self.scoring,
                n_permutations=self.n_permutations,
                imputation=self.imputation,
                random_state=rng,
            )
            for subset_key in tqdm(self.subset_value_map_)
        )

        # 3. Collect results and compute the sum
        for subset, value in sage_val_res:
            subset_key = tuple(subset)
            self.subset_value_map_[subset_key] = value

        self.importances_ = np.zeros(self.n_feature_groups_)
        for j in range(self.n_feature_groups_):
            for S_key, S_j_key in self.sum_terms_[j]:
                self.importances_[j] += (
                    self.subset_value_map_[S_key]
                    - self.subset_value_map_[S_j_key]
                )
            self.importances_[j] /= len(self.sum_terms_[j])

        return self.importances_
