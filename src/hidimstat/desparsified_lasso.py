import numbers
import warnings

import numpy as np
from joblib import Parallel, delayed
from numpy.linalg import multi_dot, norm
from scipy import stats
from scipy.linalg import inv, solve, toeplitz
from sklearn.base import check_is_fitted, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import (
    Lasso,
    LassoCV,
    MultiTaskLasso,
    MultiTaskLassoCV,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_memory

from hidimstat._utils.docstring import aggregate_docstring
from hidimstat._utils.regression import alpha_max
from hidimstat._utils.utils import (
    check_random_state,
    find_stack_level,
    generate_group_mask,
    seed_estimator,
)
from hidimstat.base_variable_importance import BaseVariableImportance
from hidimstat.statistical_tools.p_values import two_sided_pval_from_cb


class DesparsifiedLasso(BaseVariableImportance):
    """
    Desparsified Lasso Estimator (also known as Debiased Lasso)

    Statistical inference in high-dimensional regression using the desparsified Lasso.
    Provides debiased coefficient estimates, confidence intervals and p-values.
    Algorithm based on Algorithm 1 of d-Lasso and d-MTLasso in
    :footcite:t:`chevalier2020statisticalthesis`.

    Parameters
    ----------
    estimator : LassoCV or MultiTaskLassoCV instance, default=None
        Initial model for selecting relevant features. Must implement fit and predict.
        For single task use LassoCV, for multi-task use MultiTaskLassoCV.
        Set to LassoCV() if None is passed.
    model_x : Lasso or MultiTaskLasso instance, default=None
        Base model for nodewise regressions.
        Set to Lasso() if None is passed.
    centered : bool, default=True
        Whether to center X and y before fitting.
    dof_ajdustement : bool, default=False
        Whether to apply degrees of freedom adjustment for small samples.
    preconfigure_model_x_path: bool, default=False
        Whether to preconfigure model_x with n_jobs and random_state.
    alpha_max_fraction : float, default=0.01
        Only used if preconfigure_model_x_path is True. Fraction of maximum alpha to
        use when alphas=None.
    random_state : int or RandomState, default=None
        Controls randomization.
    save_model_x : bool, default=False
        Whether to save fitted nodewise regression models.
    tolerance_reid : float, default=1e-4
        Convergence tolerance for noise estimation.
    noise_method : {'AR', 'median'}, default='AR'
        Method for noise covariance estimation:
        - 'AR': Autoregressive model
        - 'median': Median correlation
    order : int, default=1
        Order of AR model if noise_method='AR'.
    stationary : bool, default=True
        Whether to assume stationary noise.
    confidence : float, default=0.95
        Confidence level for intervals.
    distribution : str, default='norm'
        Distribution for p-values, only 'norm' supported.
    epsilon_pvalue : float, default=1e-14
        Small constant to avoid numerical issues.

        .. deprecated:: 0.5.0
            Will be removed in 0.6.0.
    test : {'chi2', 'F'}, default='chi2'
        Test statistic for p-values:
        - 'chi2': Chi-squared test (large samples)
        - 'F': F-test (small samples)
    covariance : ndarray or None, default=None
        Pre-specified noise covariance matrix.
    n_jobs : int, default=1
        Number of parallel jobs.
    memory : str or Memory, default=None
        Cache for intermediate results.
    verbose : int, default=0
        Verbosity level.

    Attributes
    ----------
    estimator_: LassoCV or MultiTaskLassoCV instance
        Fitted attribute `estimator`.
    importances_ : ndarray of shape (n_features,)
        Debiased coefficient estimates for each feature.
    pvalues_ : ndarray of shape (n_features,)
        Two-sided p-values for each feature.
    pvalues_corr_ : ndarray of shape (n_features,)
        Multiple testing corrected p-values for each feature.
    sigma_hat_ : float or ndarray of shape (n_task, n_task)
        Estimated noise level.
    precision_diagonal_ : ndarray of shape (n_features)
        Diagonal entries of precision matrix.
    confidence_bound_min_ : ndarray of shape (n_features)
        Lower confidence bounds.
    confidence_bound_max_ : ndarray of shape (n_features)
        Upper confidence bounds.
    n_samples_: int
        Number of samples used to fit `estimator`.
    n_features_in_: int
        Number of features used to fit `estimator`.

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
    For all feature selection methods, please check the documentation of
    `hidimstat.BaseVariableImportance`.
    """

    def __init__(
        self,
        estimator=None,
        centered=True,
        dof_ajdustement=False,
        # parameters for model_x
        model_x=None,
        preconfigure_model_x_path=False,
        alpha_max_fraction=0.01,
        random_state=None,
        save_model_x=False,
        # parameters for reid
        tolerance_reid=1e-4,
        noise_method="AR",
        order=1,
        stationary=True,
        # parameters for tests
        confidence=0.95,
        distribution="norm",
        epsilon_pvalue=1e-14,
        test="chi2",
        covariance=None,
        # parameters for optimization
        n_jobs=1,
        memory=None,
        verbose=0,
    ):
        super().__init__()
        self.estimator = estimator
        self.centered = centered
        self.dof_ajdustement = dof_ajdustement
        # model x
        self.model_x = model_x
        self.preconfigure_model_x_path = preconfigure_model_x_path
        self.alpha_max_fraction = alpha_max_fraction
        self.save_model_x = save_model_x
        self.random_state = random_state
        # parameters for reid
        self.tolerance_reid = tolerance_reid
        self.noise_method = noise_method
        self.order = order
        self.stationary = stationary
        # parameters for test
        self.confidence = confidence
        self.distribution = distribution
        self.epsilon_pvalue = epsilon_pvalue
        self.covariance = covariance
        self.test = test
        # parameters for optimization
        self.n_jobs = n_jobs
        self.memory = memory
        self.verbose = verbose

    def _check_fit_attributes(self):
        """
        Check attributes needed during fitting of the estimator.
        """
        # Attributes that are checked outside of class:
        # confidence, distribution, n_jobs, memory, verbose
        super()._check_fit_attributes()

        if not isinstance(self.centered, bool):
            raise TypeError("'centered' needs to be a boolean.")

        if not isinstance(self.dof_ajdustement, bool):
            raise TypeError("'dof_ajdustement' needs to be a boolean.")

        if not isinstance(self.preconfigure_model_x_path, bool):
            raise TypeError(
                "'preconfigure_model_x_path' needs to be a boolean."
            )

        if not isinstance(self.alpha_max_fraction, numbers.Number):
            raise TypeError("'alpha_max_fraction' needs to be a float.")
        elif self.alpha_max_fraction <= 0:
            raise ValueError(
                "'alpha_max_fraction' needs to be strictly positive."
            )

        if not isinstance(self.save_model_x, bool):
            raise TypeError("'save_model_x' needs to be a boolean.")

        if not isinstance(self.tolerance_reid, numbers.Number):
            raise TypeError("'tolerance_reid' needs to be a float.")
        if self.tolerance_reid <= 0:
            raise ValueError("'tolerance_reid' needs to be strictly positive.")

        if not isinstance(self.noise_method, str):
            raise TypeError(
                r"'noise_method' needs to be one of {'AR', 'median'}"
            )
        if self.noise_method not in ["AR", "median"]:
            raise ValueError(
                "Unknown method for estimating the covariance matrix."
            )

        if self.model_x is not None and (
            not isinstance(self.model_x, Lasso)
            and not isinstance(self.model_x, MultiTaskLasso)
            and not isinstance(self.model_x, LassoCV)
        ):
            raise TypeError(
                r"'model_x' needs to be a Lasso, LassoCV, or a MultiTaskLasso."
            )

        if not isinstance(self.order, numbers.Number):
            raise TypeError("'order' needs to be a float.")
        if self.order <= 0:
            raise ValueError("'order' needs to be strictly positive.")

        if not isinstance(self.stationary, bool):
            raise TypeError("'stationary' needs to be a boolean.")

        if self.covariance is not None and not isinstance(
            self.covariance, np.ndarray
        ):
            raise TypeError("'covariance' needs to be a np.ndarray.")

        warnings.warn(
            "'epsilon_pvalue' is deprecated and will be removed in 0.6.0",
            DeprecationWarning,
            stacklevel=2,
        )

    def fit(self, X, y):
        """
        Fit the Desparsified Lasso model.

        This method fits the Desparsified Lasso model to provide debiased coefficient estimates
        and statistical inference for high-dimensional regression.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data matrix.
        y : array-like of shape (n_samples,) or (n_samples, n_task)
            Target values. For single task, y should be 1D.
            For multi-task, y should be 2D with shape (n_samples, n_task).

        Returns
        -------
        self : object
            Returns the instance with fitted attributes:
            - `importances_` : Desparsified coefficient estimates
            - `sigma_hat_` : Estimated noise level
            - `precision_diagonal_` : Diagonal of precision matrix
            - `clf_` : Fitted nodewise regression models (if save_model_x=True)

        Notes
        -----
        The fitting process:
        1. Centers X and y if self.centered=True
        2. Fits initial Lasso using cross-validation
        3. Estimates noise variance using Reid method
        4. Computes nodewise Lasso regressions in parallel
        5. Calculates debiased coefficients and precision matrix
        """
        self._check_fit_attributes()

        if self.estimator is None:
            self.estimator_ = LassoCV(
                max_iter=1000, tol=0.0001, eps=0.01, fit_intercept=False
            )
        else:
            self.estimator_ = self.estimator

        if isinstance(self.estimator_, LassoCV):
            self.n_task_ = 1
        elif isinstance(self.estimator_, MultiTaskLassoCV):
            self.n_task_ = -1

        model_x = self.model_x
        if self.model_x is None:
            model_x = Lasso()

        check_memory(self.memory)
        rng = check_random_state(self.random_state)
        self.estimator_ = seed_estimator(self.estimator_, rng)

        if self.n_task_ == -1:
            self.n_task_ = y.shape[1]

        # centering the data and the target variable
        if self.centered:
            X_ = StandardScaler(with_std=False).fit_transform(X)
            y_ = y - np.mean(y)
        else:
            X_ = X
            y_ = y

        self.estimator_ = self._initial_fit(self.estimator_, X_, y_)

        # Lasso regression and noise standard deviation estimation
        self.sigma_hat_ = _reid(
            self.estimator_.coef_,  # estimated support of the variable importance
            self.estimator_.predict(X_) - y_,  # compute the residual,
            tolerance=self.tolerance_reid,
            # for group
            multioutput=self.n_task_ > 1,
            method=self.noise_method,
            order=self.order,
            stationary=self.stationary,
        )

        list_model_x = [clone(model_x) for _ in range(self.n_features_in_)]
        # define the alphas for the Nodewise Lasso
        if self.preconfigure_model_x_path:
            list_alpha_max = alpha_max(X_, X_, fill_diagonal=True, axis=0)
            alphas = self.alpha_max_fraction * list_alpha_max
            list_model_x = [
                model.set_params(alpha=alpha)
                for model, alpha in zip(list_model_x, alphas, strict=False)
            ]

        gram = np.dot(X_.T, X_)  # Gram matrix

        # Calculating precision matrix (Nodewise Lasso)
        results = Parallel(
            n_jobs=self.n_jobs, verbose=self.verbose
        )(
            delayed(_joblib_compute_residuals)(
                X=X_,
                id_column=i,
                clf=seed_estimator(list_model_x[i], rng_spwan),
                gram=gram,  # gram matrix is passed to the job to avoid memory issue
                return_clf=self.save_model_x,
            )
            for i, rng_spwan in enumerate(rng.spawn(self.n_features_in_))
        )
        # Unpacking the results
        results = np.asarray(results, dtype=object)
        Z = np.stack(results[:, 0], axis=1)
        precision_diagonal = np.stack(results[:, 1])
        self.clf_ = list(results[:, 2])

        # Computing the degrees of freedom adjustment
        if self.dof_ajdustement:
            coefficient_max = np.max(np.abs(self.estimator_.coef_))
            support = np.sum(
                np.abs(self.estimator_.coef_) > 0.01 * coefficient_max
            )
            support = min(support, self.n_samples_ - 1)
            dof_factor = self.n_samples_ / (self.n_samples_ - support)
        else:
            dof_factor = 1

        # Computing Desparsified Lasso estimator and confidence intervals
        # Estimating the coefficient vector
        beta_bias = dof_factor * np.dot(y_.T, Z) / np.sum(X_ * Z, axis=0)

        # beta hat
        p = (np.dot(X_.T, Z) / np.sum(X_ * Z, axis=0)).T
        p_nodiagonal = p - np.diag(np.diag(p))
        p_nodiagonal = dof_factor * p_nodiagonal + (
            dof_factor - 1
        ) * np.identity(self.n_features_in_)
        self.importances_ = beta_bias.T - p_nodiagonal.dot(
            self.estimator_.coef_.T
        )
        # confidence intervals
        self.precision_diagonal_ = precision_diagonal * dof_factor**2

        # TODO: change this. model_x_ is never fitted, it's the list_model_x[i].
        self.model_x_ = model_x

        return self

    def _initial_fit(self, estimator, X_, y_):
        """
        Run initial fit of a sklearn estimator.

        Use during fit if an unfitted estimator was passed at instantiation.
        """
        self.n_samples_, n_features = X_.shape

        try:
            check_is_fitted(estimator)
        except NotFittedError:
            # check if max_iter is large enough
            if hasattr(estimator.cv, "n_splits") and (
                estimator.max_iter // estimator.cv.n_splits <= n_features
            ):
                estimator.set_params(
                    max_iter=n_features * estimator.cv.n_splits
                )
                warnings.warn(
                    f"'max_iter' has been increased to {estimator.max_iter}",
                    stacklevel=find_stack_level(),
                )
            # use the cross-validation for define the best alpha of Lasso
            estimator.set_params(n_jobs=self.n_jobs)
            estimator.fit(X_, y_)

        self.n_features_in_ = estimator.n_features_in_

        return estimator

    def _check_importance_attributes(self):
        """
        Check attributes needed during importance computation.
        """
        if self.test not in {"chi2", "F"}:
            raise ValueError(
                f"'test' should be on of: 'chi2', 'F'. Got: '{self.test}'"
            )

    def importance(self, X=None, y=None):
        """
        Compute desparsified lasso estimates, confidence intervals and p-values.

        Uses fitted model to calculate debiased coefficients along with confidence
        intervals and p-values. For single task regression, provides confidence
        intervals based on Gaussian approximation. For multi-task case,
        computes chi-squared or F test p-values.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data matrix.
        y : array-like of shape (n_samples,) or (n_samples, n_task)
            Target values. For single task, y should be 1D or (n_samples, 1).
            For multi-task, y should be 2D with shape (n_samples, n_task).

        Returns
        -------
        importances_ : ndarray of shape (n_features,) or (n_features, n_task)
            Desparsified lasso coefficient estimates for each feature.

        Notes
        -----
        Updates several instance attributes:
        - `importances_`: Desparsified coefficient estimates
        - `pvalues_`: Two-sided p-values
        - `pvalues_corr_`: Multiple testing corrected p-values
        - `confidence_bound_min_`: Lower confidence bounds (single task only)
        - `confidence_bound_max_`: Upper confidence bounds (single task only)

        For multi-task case, p-values are based on chi-squared or F tests,
        configured by the test parameter ('chi2' or 'F').
        """
        self._check_importance_attributes()

        if X is not None:
            warnings.warn("X won't be used.", stacklevel=find_stack_level())
        if y is not None:
            warnings.warn("y won't be used.", stacklevel=find_stack_level())

        check_is_fitted(self)

        beta_hat = self.importances_

        if self.n_task_ == 1:
            # define the quantile for the confidence intervals
            quantile = stats.norm.ppf(1 - (1 - self.confidence) / 2)
            # see definition of lower and upper bound in algorithm 1
            # in `chevalier2020statisticalthesis`:
            # quantile_(1-alpha/2) * (n**(-1/2)) * sigma * (precision_diagonal**(1/2))
            confint_radius = np.abs(
                quantile
                * self.sigma_hat_
                * np.sqrt(self.precision_diagonal_)
                / np.sqrt(self.n_samples_)
            )
            self.confidence_bound_max_ = beta_hat + confint_radius
            self.confidence_bound_min_ = beta_hat - confint_radius

            two_sided_pval, _ = two_sided_pval_from_cb(
                cb_min=self.confidence_bound_min_,
                cb_max=self.confidence_bound_max_,
                confidence=self.confidence,
                distribution=self.distribution,
            )

        else:
            covariance_hat = self.sigma_hat_
            if self.covariance is not None:
                covariance_hat = self.covariance
            theta_hat = self.n_samples_ * inv(covariance_hat)
            # Compute the two-sided p-values
            if self.test == "chi2":
                chi2_scores = (
                    np.diag(multi_dot([beta_hat, theta_hat, beta_hat.T]))
                    / self.precision_diagonal_
                )
                two_sided_pval = np.minimum(
                    2 * stats.chi2.sf(chi2_scores, df=self.n_task_), 1.0
                )
            elif self.test == "F":
                f_scores = (
                    np.diag(multi_dot([beta_hat, theta_hat, beta_hat.T]))
                    / self.precision_diagonal_
                    / self.n_task_
                )
                two_sided_pval = np.minimum(
                    2
                    * stats.f.sf(
                        f_scores, dfd=self.n_samples_, dfn=self.n_task_
                    ),
                    1.0,
                )

        self.pvalues_ = two_sided_pval
        return self.importances_

    def fdr_selection(
        self,
        fdr,
        fdr_control="bhq",
        reshaping_function=None,
        two_tailed_test=True,
    ):
        """
        Overrides the signature to set two_tailed_test=True by default.

        Returns
        -------
        selected : ndarray of int of shape (n_features,)
            Integer array indicating the selected features.
            1 indicates selected features with positive effects,
            -1 indicates selected features with negative effects,
            0 indicates non-selected features.
        """
        return super().fdr_selection(
            fdr=fdr,
            fdr_control=fdr_control,
            reshaping_function=reshaping_function,
            two_tailed_test=two_tailed_test,
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.needs_importance_data = False
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        return (
            getattr(self, "clf_", None) is not None
            and getattr(self, "importances_", None) is not None
            and getattr(self, "precision_diagonal_", None) is not None
            and getattr(self, "sigma_hat_", None) is not None
        )


def _joblib_compute_residuals(X, id_column, clf, gram, return_clf):
    """
    Compute nodewise Lasso regression for desparsified Lasso estimation.

    For feature i, regresses X[:,i] against all other features to
    obtain residuals and precision matrix diagonal entry needed for debiasing.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input data matrix.
    id_column : int
        Index of feature to regress.
    clf : sklearn estimator
        Pre-configured estimator.
    return_clf : bool
        Whether to return fitted sklearn estimator model.

    Returns
    -------
    z : ndarray of shape (n_samples,)
        Residuals from regression.
    precision_diagonal : float
        Diagonal entry i of precision matrix estimate,
        computed as n * ||z_i||^2 / <x_i, z_i>^2.
    clf : sklearn estimator or None
        Fitted Lasso model if return_clf=True, else None.

    Notes
    -----
    Uses sklearn's Lasso with precomputed Gram matrix for efficiency.
    """
    n_samples, _ = X.shape

    # Removing the column to regress against the others
    mask = generate_group_mask(X.shape[1], id_column, selected=False)
    X_minus_i = X[:, mask]
    X_i = X[:, id_column]

    clf.set_params(
        precompute=gram[
            :, generate_group_mask(gram.shape[0], id_column, selected=False)
        ][generate_group_mask(gram.shape[1], id_column, selected=False)]
    )
    # Fitting the Lasso model and computing the residuals
    clf.fit(X_minus_i, X_i)
    z = X_i - clf.predict(X_minus_i)

    # Computing the diagonal of the covariance matrix,
    # which is used as an estimation of the noise covariance.
    precision_diagonal_i = n_samples * np.sum(z**2) / np.dot(X_i, z) ** 2

    if return_clf:
        return z, precision_diagonal_i, clf
    else:
        return z, precision_diagonal_i, None


def desparsified_lasso_importance(
    X,
    y,
    estimator=LassoCV(
        eps=1e-2,
        fit_intercept=False,
        cv=KFold(n_splits=5, shuffle=True, random_state=0),
        tol=1e-3,
        max_iter=5000,
        random_state=0,
    ),
    centered=True,
    dof_ajdustement=False,
    # parameters for model_x
    model_x=Lasso(),
    preconfigure_model_x_path=True,
    alpha_max_fraction=0.01,
    save_model_x=False,
    random_state=None,
    # parameters for reid
    tolerance_reid=1e-4,
    noise_method="AR",
    order=1,
    stationary=True,
    # parameters for tests
    confidence=0.95,
    distribution="norm",
    epsilon_pvalue=1e-14,
    test="chi2",
    covariance=None,
    # parameter for optimization
    n_jobs=1,
    memory=None,
    verbose=0,
    # parameter for selections
    k_lowest=None,
    percentile=None,
    threshold_min=None,
    threshold_max=None,
):
    warnings.warn(
        "desparsified_lasso_importance is deprecated and will be removed in version 0.6.0. "
        "Please use class DesparsifiedLasso instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    methods = DesparsifiedLasso(
        estimator=estimator,
        centered=centered,
        dof_ajdustement=dof_ajdustement,
        model_x=model_x,
        preconfigure_model_x_path=preconfigure_model_x_path,
        alpha_max_fraction=alpha_max_fraction,
        save_model_x=save_model_x,
        random_state=random_state,
        tolerance_reid=tolerance_reid,
        noise_method=noise_method,
        order=order,
        stationary=stationary,
        confidence=confidence,
        distribution=distribution,
        epsilon_pvalue=epsilon_pvalue,
        test=test,
        covariance=covariance,
        n_jobs=n_jobs,
        memory=memory,
        verbose=verbose,
    )
    methods.fit_importance(X, y)
    selection = methods.pvalue_selection(
        k_lowest=k_lowest,
        percentile=percentile,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
    )
    return selection, methods.importances_, methods.pvalues_


# use the docstring of the class for the function
desparsified_lasso_importance.__doc__ = aggregate_docstring(
    [
        DesparsifiedLasso.__doc__,
        DesparsifiedLasso.__init__.__doc__,
        DesparsifiedLasso.fit_importance.__doc__,
        DesparsifiedLasso.pvalue_selection.__doc__,
    ],
    """
Returns
-------
selection : ndarray of shape (n_features,)
    Boolean array indicating selected features (True = selected)
importances : ndarray of shape (n_features,)
    Feature importance scores/test statistics. For features not selected
    during screening, scores are set to 0.
pvalues : ndarray of shape (n_features,)
    Two-sided p-values for each feature under Gaussian null hypothesis.
    For features not selected during screening, p-values are set to 1.
""",
)


def _reid(
    beta_hat,
    residual,
    tolerance=1e-4,
    multioutput=False,
    stationary=True,
    method="median",
    order=1,
):
    """
    Residual sum of squares based estimators for noise standard deviation
    estimation.

    This implementation follows the procedure described in
    :footcite:t:`fan2012variance` and :footcite:t:`reid2016study`.
    The beta_hat should correspond to the coefficient of Lasso with
    cross-validation, and the residual is based on this model.

    For group, the implementation is based on the procedure
    from :footcite:t:`chevalier2020statistical`.

    Parameters
    ----------
    beta_hat : ndarray, shape (n_features,) or (n_task, n_features)
        Estimated sparse coefficient vector from regression.

    residual : ndarray, shape (n_samples,) or (n_samples, n_task)
        Residuals from the regression model.

    tolerance : float, default=1e-4
        Threshold for considering coefficients as non-zero.

    multioutput : bool, default=False
        If True, handles multiple outputs (group case).

    stationary : bool, default=True
        Whether noise has constant magnitude across time steps.

    method : {'median', 'AR'}, (default='simple')
        Covariance estimation method:
        - 'median': Uses median correlation between consecutive time steps
        - 'AR': Uses Yule-Walker method with specified order

    order : int, default=1
        Order of AR model when method='AR'. Must be < n_task.

    Returns
    -------
    sigma_hat_raw or covariance_hat : float or ndarray
        For single output: estimated noise standard deviation
        For multiple outputs: estimated (n_task, n_task) covariance matrix

    Notes
    -----
    Implementation based on :footcite:t:`reid2016study` for single output
    and :footcite:t:`chevalier2020statistical` for multiple outputs.

    References
    ----------
    .. footbibliography::
    """
    n_task = beta_hat.shape[0] if multioutput else None

    n_samples = residual.shape[0]

    # get the number of non-zero coefficients
    # we consider that the coefficient with a value under
    # tolerance * coefficients_.max() is null
    coefficients_ = (
        np.sum(np.abs(beta_hat), axis=0)
        if len(beta_hat.shape) > 1
        else np.abs(beta_hat)
    )
    size_support = np.sum(coefficients_ > tolerance * coefficients_.max())

    # avoid dividing by 0
    size_support = min(size_support, n_samples - 1)

    # estimate the noise standard deviation (eq. 3 in `reid2016study`)
    sigma_hat_raw = norm(residual, axis=0) / np.sqrt(n_samples - size_support)

    if not multioutput:
        return sigma_hat_raw

    ## Computation of the covariance matrix for group
    else:
        if method == "median":
            print("Group reid: simple cov estimation")
        elif method == "AR":
            print(f"Group reid: {method}{order} cov estimation")
            if order > n_task - 1:
                raise ValueError(
                    "The requested AR order is to high with "
                    + "respect to the number of time steps."
                )
            elif not stationary:
                raise ValueError(
                    "The AR method is not compatible with the non-stationary"
                    + " noise assumption."
                )
        ## compute empirical correlation of the residual
        if stationary:
            # consideration of stationary noise
            # (section 2.5 of `chevalier2020statistical`)
            sigma_hat = np.median(sigma_hat_raw) * np.ones(n_task)
            # compute rho from the empirical correlation matrix
            # (section 2.5 of `chevalier2020statistical`)
            correlation_empirical = np.corrcoef(residual.T)
        else:
            sigma_hat = sigma_hat_raw
            residual_rescaled = residual / sigma_hat
            correlation_empirical = np.corrcoef(residual_rescaled.T)

        covariance_hat = None
        # Median method
        if not stationary or method == "median":
            rho_hat = np.median(np.diag(correlation_empirical, 1))
            # estimate M (section 2.5 of `chevalier2020statistical`)
            correlation_hat = toeplitz(
                np.geomspace(1, rho_hat ** (n_task - 1), n_task)
            )
            covariance_hat = np.outer(sigma_hat, sigma_hat) * correlation_hat

        # Yule-Walker method (algorithm in section 3 of `eshel2003yule`)
        elif stationary and method == "AR":
            # compute the autocorrelation coefficients of the AR model
            rho_ar = np.zeros(order + 1)
            rho_ar[0] = 1

            for i in range(1, order + 1):
                rho_ar[i] = np.median(np.diag(correlation_empirical, i))

            # solve the Yule-Walker equations (see eq.2 in `eshel2003yule`)
            R = toeplitz(rho_ar[:-1])
            coefficients_ar = solve(R, rho_ar[1:])

            # estimate the variance of the noise from the AR model
            residual_estimate = np.zeros((n_samples, n_task - order))
            for i in range(order):
                # time window used to estimate the residual from AR model
                start = order - i - 1
                end = -i - 1
                residual_estimate += (
                    coefficients_ar[i] * residual[:, start:end]
                )
            residual_difference = residual[:, order:] - residual_estimate
            sigma_epsilon = np.median(
                norm(residual_difference, axis=0) / np.sqrt(n_samples)
            )

            # estimation of the autocorrelation matrices
            rho_ar_full = np.zeros(n_task)
            rho_ar_full[: rho_ar.size] = rho_ar
            for i in range(order + 1, n_task):
                start = i - order
                end = i
                rho_ar_full[i] = np.dot(
                    coefficients_ar[::-1], rho_ar_full[start:end]
                )
            correlation_hat = toeplitz(rho_ar_full)

            # estimation of the variance of an AR process
            sigma_hat[:] = sigma_epsilon / np.sqrt(
                1 - np.dot(coefficients_ar, rho_ar[1:])
            )
            # estimation of the covariance based on the
            # correlation matrix and sigma
            # COV(X_t, X_t) = COR(X_t, X_t) * \sigma^2
            covariance_hat = np.outer(sigma_hat, sigma_hat) * correlation_hat
        else:
            raise ValueError(
                f"Not support a combination of stationnary {stationary} and method {method}."
            )

        return covariance_hat
