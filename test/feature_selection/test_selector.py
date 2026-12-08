import inspect

import numpy as np
import pytest
from sklearn.base import BaseEstimator, check_is_fitted
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold

from hidimstat import PFI, PFICV
from hidimstat.feature_selection.selector import SelectorMixin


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
