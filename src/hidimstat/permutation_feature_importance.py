import warnings

import numpy as np

from hidimstat._utils.docstring import aggregate_docstring
from hidimstat._utils.utils import check_random_state, get_array_cols
from hidimstat.base_perturbation import BasePerturbation, BasePerturbationCV


class PFI(BasePerturbation):
    """
    Permutation Feature Importance algorithm.

    This was presented in :footcite:t:`breimanRandomForests2001`.
    For each variable/group of variables, the importance is computed as the
    difference between the loss of the initial model and the loss of the model
    with the variable/group permuted.
    The method was also used in :footcite:t:`mi2021permutation`

    Parameters
    ----------
    estimator : sklearn compatible estimator
        The estimator to use for the prediction.
    scoring : srt, callable
        Strategy to evaluate the performance of the estimator to compute
        importance scores. Based on :func:`sklearn.metrics.check_scoring`.
    method : str, default=None
        The method used for making predictions. This determines the predictions
        passed to the loss function. Supported methods are "predict", and
        "predict_proba".

        .. deprecated:: 0.5.0
            Will be removed in 0.6.0. Please use parameter 'scoring' instead.
    loss : callable, default=None
        The function to compute the loss when comparing the perturbed model
        to the original model.

        .. deprecated:: 0.5.0
            Will be removed in 0.6.0. Please use parameter 'scoring' instead.
    n_permutations : int, default=50
        The number of permutations to perform. For each variable/group of variables,
        the mean of the losses over the `n_permutations` is computed.
    statistical_test : callable or str, default="ttest"
        Statistical test function for computing p-values of importance scores.
    feature_groups: dict or None, default=None
        A dictionary where the keys are the group names and the values are the
        list of column names corresponding to each features group. If None,
        the feature_groups are identified based on the columns of X.
    random_state : int or None, default=None
        The random state to use for sampling.
    n_jobs : int, default=1
        The number of jobs to run in parallel. Parallelization is done over the
        variables or groups of variables.

    Attributes
    ----------
    estimator_ : sklearn-compatible estimator
        The fitted estimator used for predictions.
    feature_groups_ : dict
        Mapping of feature groups identified during fit.
    importances_ : ndarray (n_groups,)
        Importance scores for each feature group.
    score_reference_ : float
        Score on original (non-perturbed) data.
    score_ : dict
        Score values for each permutation of each group.
    pvalues_ : ndarray of shape (n_groups,)
        P-values for importance scores.

    Methods
    -------
    fit(X, y)
        Fit variable importance estimator on input data.

    importance(X, y)
        Compute feature importance scores on input data.

    fit_importance(X, y)
        Fits the model to the data and computes feature importance scores.
        Convenience method that combines fit() and importance() into a single call.

    plot_feature_predictability(ax=None, ascending=False, feature_names=None, **seaborn_barplot_kwargs,)
        Plot feature predictability computed by the conditional samplers as a
        horizontal bar plot.

    Notes
    -----
    For all feature selection methods, please check the documentation of
    `hidimstat.BaseVariableImportance`.

    References
    ----------
    .. footbibliography::
    """

    def __init__(
        self,
        estimator=None,
        scoring=None,
        method=None,
        loss=None,
        n_permutations: int = 50,
        statistical_test="ttest",
        feature_groups=None,
        random_state: int | None = None,
        n_jobs: int = 1,
    ):
        super().__init__(
            estimator=estimator,
            scoring=scoring,
            method=method,
            loss=loss,
            n_permutations=n_permutations,
            statistical_test=statistical_test,
            feature_groups=feature_groups,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def _permutation(self, X, features_group_id, random_state=None):
        """Create the permuted data for the j-th group of covariates"""
        rng = check_random_state(random_state)
        X_perm_j = np.array(
            [
                rng.permutation(
                    get_array_cols(
                        X, self._feature_groups_ids_[features_group_id]
                    )
                )
                for _ in range(self.n_permutations)
            ]
        )
        return X_perm_j


def pfi_importance(
    estimator,
    X,
    y,
    scoring=None,
    method=None,
    loss=None,
    n_permutations: int = 50,
    test_statistic="ttest",
    feature_groups=None,
    k_best=None,
    percentile=None,
    threshold_min=None,
    threshold_max=None,
    random_state: int | None = None,
    n_jobs: int = 1,
):
    warnings.warn(
        "pfi_importance is deprecated and will be removed in version 0.6.0. "
        "Please use class PFI instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    methods = PFI(
        estimator=estimator,
        scoring=scoring,
        method=method,
        loss=loss,
        n_permutations=n_permutations,
        statistical_test=test_statistic,
        feature_groups=feature_groups,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    methods.fit_importance(X, y)
    selection = methods.importance_selection(
        k_best=k_best,
        percentile=percentile,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
    )
    return selection, methods.importances_, methods.pvalues_


# use the docstring of the class for the function
pfi_importance.__doc__ = aggregate_docstring(
    [
        PFI.__doc__,
        PFI.__init__.__doc__,
        PFI.fit_importance.__doc__,
        PFI.importance_selection.__doc__,
    ],
    """
Returns
-------
selection : ndarray of shape (n_groups,)
    Boolean array indicating selected feature groups (True = selected)
importances : ndarray of shape (n_groups,)
    Feature group importance scores/test statistics.
pvalues : ndarray of shape (n_groups,)
        P-values for importance scores.
""",
)


class PFICV(BasePerturbationCV):
    """
    Permutation Feature Importance (PFI) algorithm with Cross-Validation.

    Parameters
    ----------
    estimators: list of sklearn estimators or single sklearn estimator
        Can be a list of fitted sklearn estimators (one per fold) or a single sklearn
        estimator that will then be cloned and fitted on each fold.
    cv: cross-validation generator
        A cross-validation generator object (e.g., KFold, StratifiedKFold).
    statistical_test : callable or str, default="nb-ttest"
        Statistical test function for computing p-values from importance scores.
    scoring : srt, callable
        Strategy to evaluate the performance of the estimator to compute
        importance scores. Based on :func:`sklearn.metrics.check_scoring`.
    method : str, default=None
        The method used for making predictions. This determines the predictions
        passed to the loss function. Supported methods are "predict",
        "predict_proba", "decision_function", "transform".

        .. deprecated:: 0.5.0
            Will be removed in 0.6.0. Please use parameter 'scoring' instead.
    loss : callable, default=None
        The function to compute the loss when comparing the perturbed model
        to the original model.

        .. deprecated:: 0.5.0
            Will be removed in 0.6.0. Please use parameter 'scoring' instead.
    n_permutations : int, default=50
        The number of permutations to perform. For each variable/group of variables,
        the mean of the losses over the `n_permutations` is computed.
    feature_groups: dict or None, default=None
        A dictionary where the keys are the group names and the values are the
        list of column names corresponding to each features group. If None,
        the feature_groups are identified based on the columns of X.
    random_state : int or None, default=None
        The random state to use for sampling.
    n_jobs : int, default=1
        The number of jobs to run in parallel. Parallelization is done over the folds.

    Attributes
    ----------
    importance_estimators_ : list of PFI instances
        The PFI instances fitted on each fold.
    importances_ : ndarray of shape (n_groups, n_folds)
        The calculated importance scores for each feature group and each fold.
        Higher values indicate greater importance.
    pvalues_ : ndarray of shape (n_groups,)
        The p-values for the importance scores computed across folds.
    estimators_ : list of sklearn estimators
        List of fitted estimators for each fold.
    test_train_frac_ : float
        Fraction of test samples over train samples in each fold. Approximated as
        1 / (n_splits - 1).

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
    For all feature selection methods, please check the documentation of
    `hidimstat.BaseVariableImportance`.
    """

    def __init__(
        self,
        estimators=None,
        cv=None,
        statistical_test="nb-ttest",
        scoring=None,
        method=None,
        loss=None,
        n_permutations=50,
        feature_groups=None,
        random_state=None,
        n_jobs=1,
    ):
        super().__init__(estimators, cv, statistical_test, n_jobs)
        self.scoring = scoring
        self.method = method
        self.loss = loss
        self.n_permutations = n_permutations
        self.feature_groups = feature_groups
        self.random_state = random_state

    def _fit_single_split(self, estimator, X_train, y_train):
        """Fit a PFI instance on a single train/test split."""
        pfi = PFI(
            estimator=estimator,
            scoring=self.scoring,
            method=self.method,
            loss=self.loss,
            n_permutations=self.n_permutations,
            feature_groups=self.feature_groups,
            random_state=self.random_state,
            n_jobs=1,  # no parallelization inside the fold
        )
        pfi.fit(X_train, y_train)
        return pfi
