import numpy as np
import pytest
from sklearn.covariance import GraphicalLassoCV, LedoitWolf
from sklearn.linear_model import Lasso, LassoCV, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.svm import SVR
from sklearn.utils.estimator_checks import (
    NotFittedError,
    parametrize_with_checks,
)

from hidimstat._utils.scenario import multivariate_simulation
from hidimstat.knockoffs import (
    ModelXKnockoff,
    model_x_knockoff_importance,
    set_alpha_max_lasso_path,
)
from hidimstat.samplers import GaussianKnockoffs
from hidimstat.statistical_tools import fdp_power


def expected_failed_checks(estimator):
    if isinstance(estimator, (ModelXKnockoff, GaussianKnockoffs)):
        return {"check_fit2d_1sample": "TODO"}


ESTIMATORS_TO_CHECK = [ModelXKnockoff(), GaussianKnockoffs()]


@parametrize_with_checks(
    estimators=ESTIMATORS_TO_CHECK,
    expected_failed_checks=expected_failed_checks,
)
def test_check_estimator_sklearn(estimator, check):
    check(estimator)


###########################################################################################
#################.              Tests of attribute checks.               ##################
###########################################################################################


def test_check_ko_generator_attribute_before_fit():
    """Test checks on ko_generator attribute before fitting."""
    ko = ModelXKnockoff()
    ko.ko_generator = LassoCV()

    with pytest.raises(
        TypeError,
        match=r"'ko_generator' needs to be a hidimstat.samplers.GaussianKnockoffs",
    ):
        ko._check_fit_attributes()


def test_check_n_repeats_attribute_before_fit():
    """Test checks on n_repeats attribute before fitting."""
    ko = ModelXKnockoff()
    ko.n_repeats = "smthg"

    with pytest.raises(TypeError, match=r"'n_repeats' needs to be a number"):
        ko._check_fit_attributes()

    ko.n_repeats = -1
    with pytest.raises(
        ValueError, match=r"'n_repeats' needs to be strictly positive"
    ):
        ko._check_fit_attributes()


def test_check_centered_attribute_before_fit():
    """Test checks on centered attribute before fitting."""
    ko = ModelXKnockoff()
    ko.centered = "smthg"

    with pytest.raises(TypeError, match=r"'centered' needs to be a bool"):
        ko._check_fit_attributes()


def test_check_preconfigure_lasso_path_attribute_before_fit():
    """Test checks on preconfigure_lasso_path attribute before fitting."""
    ko = ModelXKnockoff()
    ko.preconfigure_lasso_path = "smthg"

    with pytest.raises(
        TypeError, match=r"'preconfigure_lasso_path' needs to be a bool"
    ):
        ko._check_fit_attributes()


###########################################################################################


# TODO: remove this in v0.6.0
@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
def test_knockoff_bootstrap_quantile(rng):
    """Test bootstrap knockoof with quantile aggregation"""
    n = 100
    p = 20
    signal_noise_ratio = 5
    n_repeats = 5
    fdr = 0.2
    fdp_list = []
    power_list = []
    for seed in rng.integers(low=0, high=500, size=10):
        X, y, beta, _ = multivariate_simulation(
            n, p, signal_noise_ratio=signal_noise_ratio, seed=seed
        )
        model_x_knockoff = ModelXKnockoff(
            estimator=LassoCV(),
            n_repeats=n_repeats,
            random_state=seed,
        ).fit(X, y)
        model_x_knockoff.importance()
        selected = model_x_knockoff.fdr_selection(fdr=fdr)

        fdp, power = fdp_power(selected, beta)
        fdp_list.append(fdp)
        power_list.append(power)

        assert model_x_knockoff.importances_.shape == (n_repeats, p)
        assert model_x_knockoff.pvalues_.shape == (n_repeats, p)
        assert model_x_knockoff.aggregated_pval_.shape == (p,)

    assert np.mean(fdp_list) < fdr
    assert np.mean(power_list) > 0.2


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
def test_knockoff_bootstrap_e_values(rng):
    """Test bootstrap Knockoff with e-values"""
    n = 100
    p = 20
    signal_noise_ratio = 32
    n_repeats = 5
    fdr = 0.2
    fdp_list = []
    power_list = []
    for seed in rng.integers(low=0, high=500, size=10):
        X, y, beta, _ = multivariate_simulation(
            n, p, signal_noise_ratio=signal_noise_ratio, seed=seed
        )

        # Using e-values aggregation
        model_x_knockoff = ModelXKnockoff(
            estimator=LassoCV(),
            n_repeats=n_repeats,
            random_state=seed,
        ).fit(X, y)
        model_x_knockoff.importance()
        selected = model_x_knockoff.fdr_selection(
            fdr=fdr, fdr_control="ebh", evalues=True
        )

        fdp, power = fdp_power(selected, beta)
        fdp_list.append(fdp)
        power_list.append(power)

        assert model_x_knockoff.importances_.shape == (n_repeats, p)
        assert model_x_knockoff.pvalues_.shape == (n_repeats, p)
        assert model_x_knockoff.aggregated_eval_.shape == (p,)

    assert np.mean(fdp_list) < fdr
    assert np.mean(power_list) > 0.2


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
def test_invariant_with_bootstrap():
    """Test bootstrap Knockoff"""
    n = 100
    p = 20
    signal_noise_ratio = 5
    fdr = 0.2
    X, y, beta, _ = multivariate_simulation(
        n, p, signal_noise_ratio=signal_noise_ratio, seed=0
    )
    # Single AKO (or vanilla KO) (verbose vs no verbose)
    model_x_knockoff = ModelXKnockoff(
        estimator=LassoCV(),
        ko_generator=GaussianKnockoffs(
            cov_estimator=LedoitWolf(assume_centered=True)
        ),
        random_state=0,
        n_repeats=1,
    ).fit(X, y)
    model_x_knockoff.importance()
    selected = model_x_knockoff.fdr_selection(fdr=fdr)
    fdp_power(selected, beta)

    model_x_knockoff_repeat = ModelXKnockoff(
        estimator=LassoCV(),
        ko_generator=GaussianKnockoffs(
            cov_estimator=LedoitWolf(assume_centered=True)
        ),
        random_state=0,
        n_repeats=3,
    ).fit(X, y)
    model_x_knockoff_repeat.importance()
    selected_repeat = model_x_knockoff_repeat.fdr_selection(fdr=fdr)
    fdp_power(selected_repeat, beta)

    np.testing.assert_array_equal(
        model_x_knockoff.importances_[0],
        model_x_knockoff_repeat.importances_[0],
    )
    assert not np.array_equal(
        model_x_knockoff.pvalues_, model_x_knockoff_repeat.pvalues_
    )
    assert not np.array_equal(
        model_x_knockoff.importances_, model_x_knockoff_repeat.importances_
    )
    assert not np.array_equal(selected, selected_repeat)


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
def test_model_x_knockoff(rng):
    """Test the selection of variable from knockoff"""
    fdr = 0.2
    n = 100
    p = 20
    support_size = 18
    fdp_list = []
    power_list = []
    for seed in rng.integers(low=0, high=500, size=10):
        X, y, beta, _ = multivariate_simulation(
            n, p, support_size=support_size, seed=seed
        )
        model_x_knockoff = ModelXKnockoff(
            estimator=LassoCV(), n_repeats=1, random_state=seed + 1
        ).fit(X, y)
        model_x_knockoff.importance()
        selected = model_x_knockoff.fdr_selection(fdr=fdr)

        fdp, power = fdp_power(selected, beta)
        fdp_list.append(fdp)
        power_list.append(power)

    assert np.mean(fdp_list) <= fdr
    assert np.mean(power_list) > 0.7


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(200, 50, None, 10, 0, 42, 1, 10, 0)],
    ids=["basic"],
)
def test_model_x_knockoff_estimator(data_generator):
    """Test knockoff with a crossvalidation estimator"""
    fdr = 0.2
    X, y, beta = data_generator
    model_x_knockoff = ModelXKnockoff(
        n_repeats=1,
        estimator=GridSearchCV(
            Lasso(), param_grid={"alpha": np.linspace(0.2, 0.3, 5)}
        ),
        preconfigure_lasso_path=False,
    ).fit(X, y)
    model_x_knockoff.importance()
    selected = model_x_knockoff.fdr_selection(fdr=fdr)
    fdp_power(selected, beta)

    assert selected.shape == (50,)


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(200, 20, None, 10, 0, 42, 1, 10, 0)],
    ids=["low samples"],
)
def test_estimate_distribution(data_generator):
    """
    Test different estimation of the covariance
    """
    fdr = 0.1
    X, y, beta = data_generator
    generator = GaussianKnockoffs(
        cov_estimator=GraphicalLassoCV(
            alphas=[1e-3, 1e-2, 1e-1, 1],
            cv=KFold(n_splits=5),
        ),
    )
    model_x_knockoff = ModelXKnockoff(
        n_repeats=5,
        random_state=42,
        ko_generator=generator,
    ).fit(X, y)
    model_x_knockoff.importance()
    selected = model_x_knockoff.fdr_selection(fdr=fdr)
    assert np.all(beta[selected])


@pytest.mark.filterwarnings("ignore:model_x_knockoff_importance is deprecated")
@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(100, 50, None, 10, 0, 0, 1, 10, 0)],
    ids=["low samples"],
)
def test_knockoff_function_not_centered(data_generator):
    """Test function of knockoff not centered"""
    fdr = 0.2
    p = 50
    X, y, beta = data_generator
    selected, importances, pvalues = model_x_knockoff_importance(
        X, y, centered=False, n_repeats=5, random_state=0, fdr=fdr
    )
    fdp_power(selected, beta)
    assert selected.shape == (p,)
    assert importances.shape == (5, p)
    assert pvalues.shape == (5, p)


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(200, 50, None, 10, 0, 42, 1, 10, 0)],
    ids=["basic"],
)
def test_model_x_knockoff_null(data_generator):
    """Test knockoff with a crossvalidation estimator"""
    fdr = 0.05
    X, y, beta = data_generator
    model_x_knockoff = ModelXKnockoff(
        n_repeats=1,
        estimator=GridSearchCV(
            Lasso(), param_grid={"alpha": np.linspace(0.2, 0.3, 5)}
        ),
        preconfigure_lasso_path=False,
    ).fit(X, y)
    model_x_knockoff.importance()
    selected = model_x_knockoff.fdr_selection(fdr=fdr)
    fdp_power(selected, beta)
    assert not selected.any()


@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(200, 50, None, 10, 0, 42, 1, 10, 0)],
    ids=["basic"],
)
def test_lasso_estimator_alphas(data_generator):
    """Test configuration of alphas when estimator is LassoCV depending on Scikit-Learn version."""
    n_repeats = 5
    n_alphas = 10
    X, y, _ = data_generator
    estimator = LassoCV(alphas=list(range(n_alphas)))

    model_x_knockoff = ModelXKnockoff(
        estimator=estimator,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=1,
    ).fit(X, y)

    assert all(
        len(estimator.alphas) == n_alphas
        for estimator in model_x_knockoff.estimators_
    )


##############################################################################


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(300, 20, None, 5, 0.0, 42, 1.0, np.inf, 0.0)],
    ids=["default data"],
)
def test_warning(data_generator):
    """Test if some warning are raised"""
    X, y, _ = data_generator
    model_x_knockoff = ModelXKnockoff(n_repeats=5)
    model_x_knockoff.fit(X, y)
    with pytest.warns(Warning, match="X won't be used"):
        model_x_knockoff.importance(X=X)
    with pytest.warns(Warning, match="y won't be used"):
        model_x_knockoff.importance(y=y)


@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(300, 20, None, 5, 0.0, 42, 1.0, np.inf, 0.0)],
    ids=["default data"],
)
def test_error_lasso_statistic_with_sampling_with_bad_config(data_generator):
    """Test error lasso statistic"""
    X, y, _ = data_generator
    model_x_knockoff = ModelXKnockoff(n_repeats=1, estimator=SVR())
    with pytest.raises(
        TypeError,
        match="You should not use this function to configure the estimator",
    ):
        model_x_knockoff.fit(X, y)


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(300, 20, None, 5, 0.0, 42, 1.0, np.inf, 0.0)],
    ids=["default data"],
)
def test_error_lasso_statistic_with_sampling(data_generator):
    """Test error lasso statistic"""
    X, y, _ = data_generator
    model_x_knockoff = ModelXKnockoff(
        n_repeats=1,
        estimator=SVR(),
        preconfigure_lasso_path=False,
    )
    with pytest.raises(TypeError, match="estimator should be linear"):
        model_x_knockoff.fit_importance(X, y)


@pytest.mark.filterwarnings(
    "ignore:Dimensions of 'importances_' and 'pvalues_' attributes will be swapped"
)
def test_unfitted_importance():
    """Test importance method with unfitted model"""
    model_x_knockoff = ModelXKnockoff(
        n_repeats=5,
        ko_generator=GaussianKnockoffs(
            cov_estimator=LedoitWolf(assume_centered=True)
        ),
        random_state=0,
    )

    with pytest.raises(NotFittedError):
        model_x_knockoff.importance()


@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(300, 20, None, 5, 0.0, 42, 1.0, np.inf, 0.0)],
    ids=["default data"],
)
@pytest.mark.filterwarnings("error:Dimensions of")
def test_importance_dimension_swap_warning(data_generator):
    """Test that a DeprecationWarning is issued at importance call."""
    X, y, _ = data_generator
    model_x_knockoff = ModelXKnockoff().fit(X, y)
    with pytest.raises(
        DeprecationWarning,
        match=r"Dimensions of 'importances_' and 'pvalues_'",
    ):
        model_x_knockoff.importance(X, y)


def test_hidimstat_tags():
    """Test to check that custom tag exists, and checks value of custom tags"""
    mxko = ModelXKnockoff()
    tags = mxko.__sklearn_tags__()
    assert not tags.needs_importance_data


############################## test preconfigure #######################
def test_preconfigure_LassoCV(rng):
    """Test type errors"""
    with pytest.raises(
        TypeError,
        match="You should not use this function to configure the estimator",
    ):
        set_alpha_max_lasso_path(
            estimator=RidgeCV(),
            X_ko=rng.random((10, 20)),
            n_features=10,
            y=rng.random(10),
        )


@pytest.mark.filterwarnings("error:model_x_knockoff_importance is deprecated")
def test_deprecation_warning():
    with pytest.raises(
        DeprecationWarning, match="Please use class ModelXKnockoff"
    ):
        model_x_knockoff_importance(estimator=None, X=None, y=None)


@pytest.mark.filterwarnings("error:For p-values, the fdr control")
def test_p_values_fdr_control_warning():
    mxko = ModelXKnockoff()
    mxko.importances_ = np.zeros((2, 2))
    with pytest.raises(
        UserWarning,
        match=r"For p-values, the fdr control can't be 'ebh'. Coercing value to 'bhq'",
    ):
        mxko.fdr_selection(fdr=0.8, fdr_control="ebh", evalues=False)


@pytest.mark.filterwarnings("error:For e-values, the fdr control")
def test_e_values_fdr_control_warning():
    mxko = ModelXKnockoff()
    mxko.importances_ = np.zeros((2, 2))
    with pytest.raises(
        UserWarning,
        match=r"For e-values, the fdr control needs to be 'ebh'. Coercing value to 'ebh'",
    ):
        mxko.fdr_selection(fdr=0.8, fdr_control="bhq", evalues=True)


@pytest.mark.filterwarnings(r"error:Attribute `n_features_` is deprecated")
def test_n_features_deprecation_warning():

    mxko = ModelXKnockoff()
    with pytest.raises(
        UserWarning,
        match=r"Attribute `n_features_` is deprecated and will be removed"
        "in v0.6.0. Please use `n_features_in_` instead",
    ):
        mxko.fit(np.zeros((2, 2)), np.zeros((2,)))
