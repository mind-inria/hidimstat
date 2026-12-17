import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegressionCV, RidgeCV

from hidimstat._utils.docstring import aggregate_docstring
from hidimstat._utils.utils import get_array_cols
from hidimstat.base_perturbation import BasePerturbation, BasePerturbationCV
from hidimstat.samplers.conditional_sampling import ConditionalSampler


class CFI(BasePerturbation):
    """
    Conditional Feature Importance (CFI) algorithm.
    :footcite:t:`Chamma_NeurIPS2023` and for group-level see
    :footcite:t:`Chamma_AAAI2024`.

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
    imputation_model_continuous : sklearn compatible estimator, default=RidgeCV()
        The model used to estimate the conditional distribution of a given
        continuous variable/group of variables given the others.
    imputation_model_categorical : sklearn compatible estimator, default=LogisticRegressionCV()
        The model used to estimate the conditional distribution of a given
        categorical variable/group of variables given the others. Binary is
        considered as a special case of categorical.
    feature_groups: dict or None, default=None
        A dictionary where the keys are the group names and the values are the
        list of column names corresponding to each features group. If None,
        the feature_groups are identified based on the columns of X.
    feature_types: str or list, default="auto"
        The feature type. Supported types include "auto", "continuous", and
        "categorical". If "auto", the type is inferred from the cardinality
        of the unique values passed to the `fit` method.
    categorical_max_cardinality : int, default=10
        The maximum cardinality of a variable to be considered as categorical
        when the variable type is inferred (set to "auto" or not provided).
    statistical_test : callable or str, default="ttest"
        Statistical test function for computing p-values of importance scores.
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
    fitted_samplers_ : list of hidimstat.conditional_sampling.ConditionalSampler
        The list of fitted conditional samplers used for conditional permutations.

        .. versionadded:: 0.5.0
    feature_predictability_ : ndarray of shape (n_groups,)
        Predictability of each group of variables $X^j$ from the others $X^{-j}$.
        The chosen metrics is R2 for continuous groups, and
        ROC-AUC (One-VS-Rest strategy) for categorical groups. The scores are
        computed at importance call.

        .. versionadded:: 0.5.0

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
        estimator,
        scoring=None,
        method=None,
        loss=None,
        n_permutations: int = 50,
        imputation_model_continuous=RidgeCV(),
        imputation_model_categorical=LogisticRegressionCV(l1_ratios=(0,)),
        feature_groups=None,
        feature_types="auto",
        categorical_max_cardinality: int = 10,
        statistical_test="ttest",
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
            n_jobs=n_jobs,
            feature_groups=feature_groups,
            random_state=random_state,
        )

        self.feature_types = feature_types
        self._conditionnal_samplers = []
        self.categorical_max_cardinality = categorical_max_cardinality
        self.imputation_model_categorical = imputation_model_categorical
        self.imputation_model_continuous = imputation_model_continuous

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

        # Not checking categorical_max_cardinality since it's an attribute
        # check on ConditionalSampler side.

        if self.imputation_model_continuous is None:
            raise ValueError("'imputation_model_continuous' cannot be None.")
        elif not isinstance(self.imputation_model_continuous, BaseEstimator):
            raise TypeError("Continuous imputation model invalid.")

        if self.imputation_model_categorical is None:
            raise ValueError("'imputation_model_categorical' cannot be None.")
        elif not isinstance(self.imputation_model_categorical, BaseEstimator):
            raise TypeError("Categorial imputation model invalid.")

        if isinstance(self.feature_types, str) and self.feature_types not in [
            "auto",
            "continuous",
            "categorical",
        ]:
            raise ValueError(
                "'feature_types' support only the string 'auto', 'continuous', 'categorical'."
            )
        elif isinstance(self.feature_types, list) and any(
            t not in ["auto", "continuous", "categorical"]
            for t in self.feature_types
        ):
            raise ValueError(
                "One of 'feature_types' is not 'auto', 'continuous', 'categorical'."
            )
        elif not isinstance(self.feature_types, str) and not isinstance(
            self.feature_types, list
        ):
            raise TypeError(
                "'feature_types' needs to be a str or list of str."
            )

    def fit(self, X, y=None):
        """
        Fit the imputation models.

        Parameters
        ----------
        X: array-like of shape (n_samples, n_features)
            The input samples.
        y: array-like of shape (n_samples,)
            Not used, only present for consistency with the sklearn API.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        super().fit(X, y)

        if isinstance(self.feature_types, str):
            self.feature_types = [
                self.feature_types for _ in range(self.n_feature_groups_)
            ]

        self._conditionnal_samplers = [
            ConditionalSampler(
                data_type=self.feature_types[features_group_id],
                model_regression=(
                    None
                    if self.imputation_model_continuous is None
                    else clone(self.imputation_model_continuous)
                ),
                model_categorical=(
                    None
                    if self.imputation_model_categorical is None
                    else clone(self.imputation_model_categorical)
                ),
                categorical_max_cardinality=self.categorical_max_cardinality,
            )
            for features_group_id in range(self.n_feature_groups_)
        ]

        # Parallelize the fitting of the covariate estimators
        self.fitted_samplers_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._joblib_fit_one_features_group)(
                conditional_sampler, X, feature_groups_ids
            )
            for feature_groups_ids, conditional_sampler in zip(
                self._feature_groups_ids_,
                self._conditionnal_samplers,
                strict=False,
            )
        )

        return self

    def _joblib_fit_one_features_group(
        self, conditional_sampler, X, feature_groups_ids
    ):
        """
        Fit a single conditional sampler, for a single group of features.
        This method is parallelized.
        """
        X_j = get_array_cols(X, feature_groups_ids)
        X_minus_j = get_array_cols(X, feature_groups_ids, drop=True)
        sampler_ = conditional_sampler.clone()
        sampler_.fit(X_minus_j, X_j)
        return sampler_

    def _permutation(self, X, features_group_id, random_state=None):
        """Sample from the conditional distribution using a permutation of the
        residuals.
        """
        X_j = get_array_cols(X, self._feature_groups_ids_[features_group_id])
        X_minus_j = get_array_cols(
            X, self._feature_groups_ids_[features_group_id], drop=True
        )
        return self.fitted_samplers_[features_group_id].sample(
            X_minus_j,
            X_j,
            n_samples=self.n_permutations,
            random_state=random_state,
        )

    def _joblib_compute_one_feature_predictability(
        self, conditional_sampler, X, features_group_ids
    ):
        """
        Compute the predictability of one feature group from a single conditional sampler.
        """
        X_j = get_array_cols(X, features_group_ids)
        X_minus_j = get_array_cols(X, features_group_ids, drop=True)
        return conditional_sampler.feature_predictability(X_minus_j, X_j)

    def importance(self, X, y, feat_predictability=True):
        """
        Compute the importance scores for each group of covariates, and the
        predictability of each group from the others.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples to compute importance scores for.
        y : array-like of shape (n_samples,)
            The target values.
        feat_predictability : bool, default=True
            Decides whether to compute feature predictability or not.

        Returns
        -------
        importances_ : ndarray of shape (n_groups,)
            The importance scores for each feature group.
        """
        importances = super().importance(X, y)

        if feat_predictability:
            self.feature_predictability_ = np.asarray(
                Parallel(n_jobs=self.n_jobs)(
                    delayed(self._joblib_compute_one_feature_predictability)(
                        sampler, X, feature_groups_ids
                    )
                    for feature_groups_ids, sampler in zip(
                        self._feature_groups_ids_,
                        self.fitted_samplers_,
                        strict=True,
                    )
                )
            )
        return importances

    def plot_feature_predictability(
        self,
        ax=None,
        ascending=False,
        feature_names=None,
        **seaborn_barplot_kwargs,
    ):
        """
        Plot feature predictability computed by the conditional samplers as a horizontal bar plot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes or None, (default=None)
            Axes object to draw the plot onto, otherwise uses the current Axes.
        ascending: bool, default=False
            Whether to sort features by ascending importance.
        **seaborn_barplot_kwargs : additional keyword arguments
            Additional arguments passed to seaborn.barplot.
            https://seaborn.pydata.org/generated/seaborn.barplot.html

        Returns
        -------
        ax : matplotlib.axes.Axes
            The Axes object with the plot.
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError as e:
            raise Exception(
                "You need to install the seaborn package to use this functionality."
            ) from e

        if ax is None:
            _, ax = plt.subplots()

        if feature_names is None:
            feature_names = list(self.feature_groups_.keys())
        elif not isinstance(feature_names, list):
            raise TypeError("'feature_names' should be a list")

        if not hasattr(self, "feature_predictability_"):
            raise RuntimeError(
                "Attribute 'feature_predictability_' has not been computed."
                "Please call the 'importance' method with feat_predictability=True."
            )

        df = pd.DataFrame(
            {
                "Predictability": self.feature_predictability_,
                "Feature": feature_names,
            }
        )
        # Sort features by decreasing mean importance
        mean_predictability = df.groupby("Feature").mean()
        sorted_features = mean_predictability.sort_values(
            by="Predictability", ascending=ascending
        ).index
        df["Feature"] = pd.Categorical(
            df["Feature"],
            categories=sorted_features,
            ordered=True,
        )
        sns.barplot(
            df,
            x="Predictability",
            y="Feature",
            ax=ax,
            **seaborn_barplot_kwargs,
        )
        sns.despine(ax=ax)
        ax.set_ylabel("")
        return ax

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "fitted_samplers_") and all(
            m.model is not None for m in self.fitted_samplers_
        )


def cfi_importance(
    estimator,
    X,
    y,
    scoring="mean_squared_error",
    method=None,
    loss=None,
    n_permutations: int = 50,
    imputation_model_continuous=RidgeCV(),
    imputation_model_categorical=LogisticRegressionCV(l1_ratios=(0,)),
    feature_groups=None,
    feature_types="auto",
    categorical_max_cardinality: int = 10,
    test_statistic="ttest",
    k_best=None,
    percentile=None,
    threshold_max=None,
    threshold_min=None,
    random_state: int | None = None,
    n_jobs: int = 1,
):
    warnings.warn(
        "cfi_importance is deprecated and will be removed in version 0.6.0. "
        "Please use class CFI instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    methods = CFI(
        estimator=estimator,
        scoring=scoring,
        method=method,
        loss=loss,
        n_permutations=n_permutations,
        imputation_model_continuous=imputation_model_continuous,
        imputation_model_categorical=imputation_model_categorical,
        feature_groups=feature_groups,
        feature_types=feature_types,
        categorical_max_cardinality=categorical_max_cardinality,
        statistical_test=test_statistic,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    methods.fit_importance(X, y)
    selection = methods.importance_selection(
        k_best=k_best,
        percentile=percentile,
        threshold_max=threshold_max,
        threshold_min=threshold_min,
    )
    return selection, methods.importances_, methods.pvalues_


# use the docstring of the class for the function
cfi_importance.__doc__ = aggregate_docstring(
    [
        CFI.__doc__,
        CFI.__init__.__doc__,
        CFI.fit_importance.__doc__,
        CFI.importance_selection.__doc__,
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


class CFICV(BasePerturbationCV):
    """
    Conditional Feature Importance (CFI) algorithm with Cross-Validation.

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
    imputation_model_continuous : sklearn compatible estimator, default=RidgeCV()
        The model used to estimate the conditional distribution of a given
        continuous variable/group of variables given the others.
    imputation_model_categorical : sklearn compatible estimator, default=LogisticRegressionCV()
        The model used to estimate the conditional distribution of a given
        categorical variable/group of variables given the others. Binary is
        considered as a special case of categorical.
    feature_groups: dict or None, default=None
        A dictionary where the keys are the group names and the values are the
        list of column names corresponding to each features group. If None,
        the feature_groups are identified based on the columns of X.
    feature_types: str or list, default="auto"
        The feature type. Supported types include "auto", "continuous", and
        "categorical". If "auto", the type is inferred from the cardinality
        of the unique values passed to the `fit` method.
    categorical_max_cardinality : int, default=10
        The maximum cardinality of a variable to be considered as categorical
        when the variable type is inferred (set to "auto" or not provided).s.
    random_state : int or None, default=None
        The random state to use for sampling.
    n_jobs : int, default=1
        The number of jobs to run in parallel. Parallelization is done over the folds.

    Attributes
    ----------
    importance_estimators_ : list of CFI instances
        The CFI instances fitted on each fold.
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
        estimators,
        cv,
        statistical_test="nb-ttest",
        scoring="mean_squared_error",
        method=None,
        loss=None,
        n_permutations=50,
        imputation_model_continuous=RidgeCV(),
        imputation_model_categorical=LogisticRegressionCV(l1_ratios=(0,)),
        feature_groups=None,
        feature_types="auto",
        categorical_max_cardinality=10,
        random_state=None,
        n_jobs=1,
    ):
        super().__init__(estimators, cv, statistical_test, n_jobs)
        self.scoring = scoring
        self.method = method
        self.loss = loss
        self.n_permutations = n_permutations
        self.imputation_model_continuous = imputation_model_continuous
        self.imputation_model_categorical = imputation_model_categorical
        self.feature_groups = feature_groups
        self.feature_types = feature_types
        self.categorical_max_cardinality = categorical_max_cardinality
        self.random_state = random_state

    def _fit_single_split(self, estimator, X_train, y_train):
        """Fit a CFI instance on a single train/test split."""
        cfi = CFI(
            estimator=estimator,
            scoring=self.scoring,
            method=self.method,
            loss=self.loss,
            n_permutations=self.n_permutations,
            imputation_model_continuous=self.imputation_model_continuous,
            imputation_model_categorical=self.imputation_model_categorical,
            feature_groups=self.feature_groups,
            feature_types=self.feature_types,
            categorical_max_cardinality=self.categorical_max_cardinality,
            random_state=self.random_state,
            n_jobs=1,  # no parallelization inside the fold
        )
        cfi.fit(X_train, y_train)
        return cfi
