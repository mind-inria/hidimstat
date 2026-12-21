import numbers

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import check_is_fitted, clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_array, check_X_y
from tqdm import tqdm

from hidimstat._utils.utils import (
    check_random_state,
    check_scoring,
    check_statistical_test,
)
from hidimstat.base_variable_importance import (
    BaseVariableImportance,
    GroupVariableImportanceMixin,
)


class BasePerturbation(GroupVariableImportanceMixin, BaseVariableImportance):
    """
    Abstract base class for model-agnostic variable importance measures using
    perturbation techniques.

    Parameters
    ----------
    estimator : sklearn-compatible estimator
        The estimator that will be used for predictions.
        It will be automatically fitted if it has not already been.
    scoring : srt, callable
        Strategy to evaluate the performance of the estimator to compute
        importance scores. Based on :func:`sklearn.metrics.check_scoring`.
    n_permutations : int, default=50
        Number of permutations for each feature group.
    statistical_test : callable or str, default="nb-ttest"
        Statistical test function for computing p-values from importance scores.
        One of 'ttest', 'wilcoxon', 'nb-ttest', 'hrt'. The
        holdout randomization tests are only valid for :class:`~hidimstat.CFI`.
    feature_groups : dict or None, default=None
        Mapping of group names to lists of feature indices or names. If None, groups are inferred.
    n_jobs : int, default=1
        Number of parallel jobs for computation.
    random_state : int or None, default=None
        Seed for reproducible permutations.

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

    Notes
    -----
    This class is abstract. Subclasses must implement the `_permutation` method
    to define how feature groups are perturbed.
    For all feature selection methods, please check the documentation of
    `hidimstat.BaseVariableImportance`.
    """

    def __init__(
        self,
        estimator=None,
        scoring=None,
        n_permutations: int = 50,
        statistical_test="ttest",
        feature_groups=None,
        n_jobs: int = 1,
        random_state=None,
    ):
        super().__init__(feature_groups=feature_groups)
        BaseVariableImportance.__init__(self)
        self.estimator = estimator
        self.scoring = scoring

        self.n_permutations = n_permutations
        self.statistical_test = statistical_test
        self.n_jobs = n_jobs

        # internal variables
        self._n_groups = None
        self._groups_ids = None
        self.random_state = random_state

    def _check_fit_attributes(self):
        """
        Check attributes needed during fitting of the estimator.
        """
        super()._check_fit_attributes()
        BaseVariableImportance._check_fit_attributes(self)

        if not isinstance(self.n_permutations, numbers.Number):
            raise TypeError("'n_permutations' must be a float.")
        if self.n_permutations <= 0:
            raise ValueError("'n_permutations' must be strictly positive.")

    def fit(self, X, y=None):
        """
        Initialize feature groups based on input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.
        y : array-like, optional
            The target values. Not used, present for API consistency.
            Defaults to None.

        Returns
        -------
        self : object
            Returns the instance itself to enable method chaining.

        See Also
        --------
        hidimstat.base_variable_importance.GroupVariableImportanceMixin.fit : Parent class fit method that performs the actual initialization.
        """
        self._check_fit_attributes()
        check_array(X)

        # variable set in importance
        self.score_reference_ = None
        self.score_ = None

        self.estimator_ = self._initial_fit(self.estimator, X, y)

        self.n_features_in_ = self.estimator_.n_features_in_

        super().fit(X, y)
        return self

    def _check_compatibility(self, X):
        """Check compatibility between input data and fitted model."""
        super()._check_compatibility(X)

    def _permutation(self, X, features_group_id, random_state=None):
        """Method for creating the permuted data for the j-th group of covariates."""
        raise NotImplementedError

    def _run_all_importance_checks(self, X):
        """
        Run all checks needed for importance() execution.

        Parameters
        ----------
        X: array-like of shape (n_samples, n_features)
            The input samples.
        """
        check_is_fitted(self)
        self._check_compatibility(X)
        self._statistical_test_ = check_statistical_test(self.statistical_test)
        self.scoring_ = check_scoring(
            estimator=self.estimator_, scoring=self.scoring
        )
        self._rng_ = check_random_state(self.random_state)

    def _joblib_score_one_feature_group(
        self, X, y, features_group_id, random_state=None
    ):
        """
        Perform scoring of the data for a given
        group of variables. This function is parallelized.

        Parameters
        ----------
        X: array-like of shape (n_samples, n_features)
            The input samples.
        features_group_id: int
            The index of the group of variables.
        random_state:
            The random state to use for sampling.

        Returns
        -------
        list_score: array-like of shape (n_permutations,)
            The scores of the predictions after perturbation of the data for each
            group of variables.
        """
        features_group_ids = self._feature_groups_ids_[features_group_id]
        non_features_group_ids = np.delete(
            np.arange(X.shape[1]), features_group_ids
        )
        # Create an array X_perm_j of shape (n_permutations, n_samples, n_features)
        # where the j-th group of covariates is permuted
        X_perm = np.empty((self.n_permutations, X.shape[0], X.shape[1]))
        # This also works with pandas DataFrame
        X_perm[:, :, non_features_group_ids] = np.delete(
            X, features_group_ids, axis=1
        )
        X_perm[:, :, features_group_ids] = self._permutation(
            X, features_group_id=features_group_id, random_state=random_state
        )
        if isinstance(X, pd.DataFrame):
            X_perm = [
                pd.DataFrame(X_perm_j, columns=X.columns)
                for X_perm_j in X_perm
            ]
        list_score = [
            self.scoring_(self.estimator_, X_group_perm, y)
            for X_group_perm in X_perm
        ]
        return list_score

    def _compute_score_reference(self, X, y):
        """
        Compute the score reference to which predictions from perturbed data
        will be compared.

        Parameters
        ----------
        X: array-like of shape (n_samples, n_features)
            The input samples.

        y: array-like of shape (n_samples,)
            The input groundtruth.

        Returns
        -------
        score: float
            The score of the underlying estimator on the data.
        """
        return self.scoring_(self.estimator_, X, y)

    def _compute_score_difference(self):
        """
        Compute the score difference between the reference score
        and the score computed from perturbed data.

        Returns
        -------
        score: array-like of shape (self.n_feature_groups_, n_samples)
            The score difference.
        """
        return np.array(
            [
                self.score_[j] - self.score_reference_
                for j in range(self.n_feature_groups_)
            ]
        )

    def _compute_importance(self, X, y):
        """
        Run the importance computation.

        Parameters
        ----------
        X: array-like of shape (n_samples, n_features)
            The input samples.

        y: array-like of shape (n_samples,)
            The input groundtruth.

        Returns
        -------
        score: array-like of shape (self.n_feature_groups_, n_samples)
            The score difference.
        """
        self.score_reference_ = self._compute_score_reference(X, y)
        # Parallelize the computation of the importance scores for each group
        out_list = Parallel(n_jobs=self.n_jobs)(
            delayed(self._joblib_score_one_feature_group)(
                X, y, features_group_id, random_state=child_state
            )
            for features_group_id, child_state in enumerate(
                self._rng_.spawn(self.n_feature_groups_)
            )
        )
        self.score_ = np.stack(out_list, axis=0)
        score_differences_ = self._compute_score_difference()
        self.importances_ = np.mean(score_differences_, axis=1)

        return score_differences_

    def _run_statistical_tests(self, score_differences):
        """
        Run statistical tests on score differences.

        Parameters
        ----------
        score_differences: array-like of shape (self.n_feature_groups_, n_samples)
            The score differences on which to run the statistical tests.
        """
        self.pvalues_ = self._statistical_test_(score_differences).pvalue

        if self.pvalues_.shape[0] != self.n_feature_groups_:
            raise ValueError(
                "The statistical test doesn't provide the correct dimension."
            )

    def importance(self, X, y):
        """
        Compute the importance scores for each group of covariates.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples to compute importance scores for.
        y : array-like of shape (n_samples,)

        Returns
        -------
        importances_ : ndarray of shape (n_groups,)
            The importance scores for each feature group.
            A larger score indicates greater importance of that group.

        Notes
        -----
        The importance score for each group is calculated as the mean increase in score
        when that group is perturbed, compared to the reference score.
        A higher importance score indicates that perturbing that group leads to
        worse model performance, suggesting those features are more important.
        When no group has been specified, the importance is computed for each single
        feature.
        """
        self._run_all_importance_checks(X)
        score_differences_ = self._compute_importance(X, y)
        self._run_statistical_tests(score_differences_)

        return self.importances_

    def _check_importance(self):
        """
        Checks if the score has been computed.
        """
        check_is_fitted(self)
        BaseVariableImportance._check_importance(self)
        if (
            getattr(self, "score_reference_", None) is None
            or getattr(self, "score_", None) is None
        ):
            raise ValueError(
                "The importance method need to be called before calling this method."
            )


class BasePerturbationCV(BaseVariableImportance):
    """
    Base class for perturbation methods with cross-validation.

    This class extends the BasePerturbation class to handle cross-validated. The fit
    is performed iteratively on each fold, and the importance is computed by computing
    the mean score over samples of each fold. The statistical test is performed on the
    importance scores obtained from each fold.

    Parameters
    ----------
    estimators: list of sklearn estimators or single sklearn estimator
        Can be a list of fitted sklearn estimators (one per fold) or a single sklearn
        estimator that will then be cloned and fitted on each fold.
    cv: cross-validation generator
        A cross-validation generator object (e.g., KFold, StratifiedKFold).
    statistical_test : callable or str, default="nb-ttest"
        Statistical test function for computing p-values from importance scores.
        Defaults to Nadeau-Bengio test to deal with correlation across folds
    n_jobs : int, default=1
        Number of parallel jobs for computation. Parallelization is done over the folds.

    Attributes
    ----------
    importance_estimators_ : list of BasePerturbation instances
        List of BasePerturbation instances for each fold.
    importances_ : ndarray of shape (n_groups, n_folds)
        Importance scores for each fold and each group of covariates.
    pvalues_ : ndarray of shape (n_groups,)
        P-values for importance scores computed across folds.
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
    """

    def __init__(
        self,
        estimators=None,
        cv=None,
        statistical_test="nb-ttest",
        n_jobs: int = 1,
    ):
        self.estimators = estimators
        self.cv = cv
        self.statistical_test = statistical_test
        self.n_jobs = n_jobs

    def _initial_fit(self, estimators, cv, X, y):
        """Initial fit of the sklearn estimators on each fold.
        If the estimators are already fitted, they are used as is. Otherwise,
        they are cloned and fitted on each fold.

        Parameters
        ----------
        estimators: list of sklearn estimators or single sklearn estimator
            Can be a list of fitted sklearn estimators (one per fold) or a
            single sklearn estimator that will then be cloned and fitted on
            each fold.
        cv: cross-validation generator
            A cross-validation generator object (e.g., KFold, StratifiedKFold).
        X: array-like of shape (n_samples, n_features)
            The input samples.
        y: array-like of shape (n_samples,)
            The target values.

        Returns
        -------
        fitted_estimators: list of sklearn estimators
            List of fitted estimators for each fold.
        """
        if estimators is None:
            raise ValueError(
                "'estimator' must be a valid sklearn compatible estimator or "
                "a list of fitted sklearn estimators (one per fold)."
            )
        elif isinstance(estimators, list):
            if len(estimators) != cv.get_n_splits():
                raise ValueError(
                    "If estimators is a list, its length must be equal to the number of folds."
                )
            else:
                try:
                    for est in estimators:
                        check_is_fitted(est)
                    fitted_estimators = estimators
                except NotFittedError as e:
                    print(
                        "One of the provided estimators is not fitted. All "
                        "estimators will be re-fitted."
                    )
                    fitted_estimators = Parallel(n_jobs=self.n_jobs)(
                        delayed(
                            lambda est, X_tr, y_tr: clone(est).fit(X_tr, y_tr)
                        )(
                            estimators[fold_idx],
                            X[train_idx],
                            y[train_idx],
                        )
                        for fold_idx, (train_idx, _) in enumerate(
                            self.cv.split(X, y)
                        )
                    )
        else:
            fitted_estimators = Parallel(n_jobs=self.n_jobs)(
                delayed(lambda est, X_tr, y_tr: clone(est).fit(X_tr, y_tr))(
                    self.estimators, X[train_idx], y[train_idx]
                )
                for train_idx, _ in tqdm(
                    self.cv.split(X, y),
                    total=self.cv.get_n_splits(),
                    desc="Fitting estimators for each fold",
                )
            )
        return fitted_estimators

    def _fit_single_split(self, estimator, X_train, y_train):
        """
        Fit the estimator on the training data for a single split.
        """
        raise NotImplementedError

    def fit(self, X, y):
        """
        Fit the importance estimators on each fold of the cross-validation.
        """
        if self.estimators is None:
            raise ValueError(
                "'estimator' must be a valid sklearn compatible estimator."
            )

        if self.cv is None:
            raise ValueError("'cv' must be valid cross-validation generator.")

        check_X_y(X, y)

        self.test_train_frac_ = 1 / (self.cv.get_n_splits() - 1)

        self.importances_ = None
        self.pvalues_ = None
        self.importance_estimators_ = None

        self.estimators_ = self._initial_fit(self.estimators, self.cv, X, y)

        self.importance_estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_single_split)(
                estimator, X[train_idx], y[train_idx]
            )
            for (train_idx, _), estimator in tqdm(
                zip(self.cv.split(X, y), self.estimators_, strict=False),
                total=self.cv.get_n_splits(),
                desc="Fitting importance estimators for each fold",
            )
        )
        self.n_features_in_ = self.estimators_[0].n_features_in_
        return self

    def _importance_single_split(self, importance_estimator, X_test, y_test):
        """
        Compute the importance scores for each group of features for a train/test split.
        """
        importance_estimator._run_all_importance_checks(X_test)
        importance_estimator._compute_importance(X_test, y_test)

        return importance_estimator

    def importance(self, X, y):
        """
        Compute the importance scores using cross-validation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples to compute importance scores for.
        y : array-like of shape (n_samples,)

        Returns
        -------
        importances_ : ndarray of shape (n_groups, n_folds)
            The importance scores for each group of features.
        """
        statistical_test = check_statistical_test(
            self.statistical_test, test_frac=self.test_train_frac_
        )

        self.importance_estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._importance_single_split)(
                importance_estimator, X[test_idx], y[test_idx]
            )
            for (_, test_idx), importance_estimator in tqdm(
                zip(
                    self.cv.split(X, y),
                    self.importance_estimators_,
                    strict=False,
                ),
                total=self.cv.get_n_splits(),
                desc="Computing importance scores over folds",
            )
        )
        importance_list = [
            imp_est.importances_ for imp_est in self.importance_estimators_
        ]
        self.importances_ = np.stack(importance_list, axis=1)
        # Compute p-values across folds for each group
        self.pvalues_ = statistical_test(self.importances_).pvalue

        return self.importances_

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "estimators_")
