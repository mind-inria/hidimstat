import inspect

import numpy as np
import pytest
from sklearn.base import BaseEstimator, check_is_fitted
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import KFold, train_test_split

from hidimstat import CFICV, PFI, PFICV
from hidimstat.feature_selection.selector import (
    FDRSelect,
    FWERSelect,
    PValueSelect,
    SelectorMixin,
    SelectTopK,
)


def test_estimator_parameter():
    """Test estimator parameter checks of Selector"""
    selector = SelectorMixin(estimator=None)

    with pytest.raises(
        TypeError, match=r"'estimator' is not an instance of a hidimstat"
    ):
        selector._check_fit_parameters()

    selector.estimator = BaseEstimator()

    with pytest.raises(
        TypeError, match=r"'estimator' is not an instance of a hidimstat"
    ):
        selector._check_fit_parameters()

    pfi = PFI()
    selector.estimator = pfi

    with pytest.warns(
        UserWarning, match=r"An instance of BasePerturbation was given"
    ):
        selector._check_fit_parameters()
        assert isinstance(selector.estimator, PFICV)

        # Now we check that the fallback from PFI to PFICV worked
        # Get all init parameters of PFI
        signature = inspect.signature(pfi.__class__).parameters
        pfi_init_params = {}
        for name in signature:
            pfi_init_params[name] = getattr(pfi, name)

        # Get all init parameters of PFICV
        signature = inspect.signature(selector.estimator.__class__).parameters
        pficv_init_params = {}
        for name in signature:
            pficv_init_params[name] = getattr(selector.estimator, name)

        # Make sure that all parameters from PFI and PFICV are equal
        assert pfi_init_params["estimator"] == pficv_init_params["estimators"]
        del pfi_init_params["estimator"]
        del pficv_init_params["estimators"]

        for name in pfi_init_params:
            assert pfi_init_params[name] == pficv_init_params[name]


def test_estimator_cloning_in_fitting():
    """Test that estimator attribute is cloned during fitting."""
    pficv = PFICV(
        estimators=LassoCV(),
        cv=KFold(),
    )
    selector = SelectorMixin(estimator=pficv)
    selector.fit(
        X=np.zeros((10, 2)),
        y=np.zeros(
            10,
        ),
    )

    assert hasattr(selector, "estimator_")
    check_is_fitted(selector.estimator_)

    with pytest.raises(NotFittedError):
        check_is_fitted(selector.estimator)


@pytest.mark.parametrize(
    "n_samples, n_features, n_targets, support_size, rho, seed, value, signal_noise_ratio, rho_serial",
    [(100, 5, None, 2, 0, 42, 1, 10, 0)],
    ids=["basic data"],
)
@pytest.mark.parametrize(
    "test_selector",
    [
        SelectTopK(estimator=None, k_best=2),
        PValueSelect(estimator=None),
        FDRSelect(estimator=None, fdr=0.2),
        FWERSelect(estimator=None, fwer=0.2),
    ],
    ids=["topk", "pvalue", "fdr", "fwer"],
)
def test_selector_selection(data_generator, test_selector):
    """Testing feature selection on noisy data."""
    X, y, important_features = data_generator
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0)

    regression_model = LinearRegression()
    regression_model.fit(X_train, y_train)

    cficv = CFICV(
        estimators=regression_model,
        cv=KFold(),
        n_permutations=20,
        scoring="mean_squared_error",
        random_state=0,
    )
    selector = test_selector
    selector.estimator = cficv
    selector.fit(X_train, y_train)
    transformed_X = selector.transform(X_test)

    assert transformed_X.shape[1] == important_features.sum()
    np.testing.assert_array_equal(selector.selected_, important_features)
