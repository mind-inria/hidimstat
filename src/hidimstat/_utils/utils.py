import inspect
import numbers
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.random import RandomState
from packaging.version import parse
from scipy.stats import ttest_1samp, wilcoxon
from sklearn import __version__ as sklearn_version
from sklearn.base import is_classifier, is_regressor
from sklearn.metrics import (
    get_scorer,
    log_loss,
    make_scorer,
    mean_squared_error,
)

import hidimstat as hd
from hidimstat.statistical_tools.holdout_randomization_test import (
    holdout_randomization_test,
)
from hidimstat.statistical_tools.nadeau_bengio_ttest import nadeau_bengio_ttest

SKLEARN_LT_1_7 = parse(sklearn_version).minor < 7
SKLEARN_LT_1_8 = parse(sklearn_version).minor < 8
SKLEARN_LT_1_9 = parse(sklearn_version).minor < 9
SKLEARN_LT_1_10 = parse(sklearn_version).minor < 10

__all__ = [
    "check_loss_method_parameter",
    "check_random_state",
    "check_scoring",
    "check_statistical_test",
    "check_vim_predict_method",
    "find_stack_level",
    "generate_group_mask",
    "get_array_cols",
    "make_sklearn_estimator",
    "seed_estimator",
]


def make_sklearn_estimator(estimator_cls, **kwargs):
    """Internal method to handle deprecated arguments on various Scikit Learn versions during estimator instantiation."""
    kwargs = kwargs.copy()

    if estimator_cls.__name__ == "LassoCV":
        if SKLEARN_LT_1_7 and "alphas" in kwargs:
            kwargs["n_alphas"] = kwargs.pop("alphas")
        elif not SKLEARN_LT_1_7 and "n_alphas" in kwargs:
            kwargs["alphas"] = kwargs.pop("n_alphas")

    elif estimator_cls.__name__ == "LogisticRegressionCV":
        if not SKLEARN_LT_1_9 and "penalty" in kwargs:
            penalty = kwargs.pop("penalty")
            if penalty == "l1":
                kwargs["l1_ratios"] = (1,)
            elif penalty == "l2":
                kwargs["l1_ratios"] = (0,)
        elif SKLEARN_LT_1_9 and "l1_ratios" in kwargs:
            if kwargs["l1_ratios"] == (1,):
                kwargs["penalty"] = "l1"
            elif kwargs["l1_ratios"] == (0,):
                kwargs["penalty"] = "l2"
        if not SKLEARN_LT_1_8:
            # TODO: remove this when sklearn min reaches 1.10
            kwargs["use_legacy_attributes"] = True

    try:
        est = estimator_cls(**kwargs)
    except TypeError:
        # Workaround for inexistent "use_legacy_attributes" for sklearn < 1.8
        kwargs.pop("use_legacy_attributes")
        est = estimator_cls(**kwargs)
    return est


def check_vim_predict_method(method):
    """
    Validates that the method is a valid scikit-learn prediction method for variable importance measures.

    Parameters
    ----------
    method : str
        The scikit-learn prediction method to validate.

    Returns
    -------
    str
        The validated method if valid.

    Raises
    ------
    ValueError
        If the method is not one of the standard scikit-learn prediction methods:
        'predict', 'predict_proba' or 'decision_function'.
    """
    if method in ["predict", "predict_proba", "decision_function"]:
        return method
    else:
        raise ValueError(
            f"The method {method} is not a valid method "
            "for variable importance measure prediction"
        )


def generate_group_mask(array_size, indexes, selected=True):
    """
    Generates a mask to select indexes or its opposite.
    """
    mask = np.full(array_size, not selected, dtype=bool)
    mask[indexes] = selected
    return mask


def get_array_cols(X, columns_ids, drop=False):
    """
    Retrieves columns from X depending on type numpy array or pandas DataFrame,
    or drops them from X.
    """
    mask = generate_group_mask(X.shape[1], columns_ids, selected=not drop)
    if isinstance(X, pd.DataFrame):
        return X[X.columns[mask]]
    else:
        return X[:, mask]


def _get_fitted_attributes(cls):
    """
    Get all attributes from a class that end with a single underscore
    and doesn't start with one underscore.

    Parameters
    ----------
    cls : class
        The class to inspect for attributes.

    Returns
    -------
    list
        A list of attribute names that end with a single underscore but not double underscore.
    """
    # Get all attributes and methods of the class
    all_attributes = dir(cls)

    # Filter out attributes that start with an underscore
    filtered_attributes = [
        attr for attr in all_attributes if not attr.startswith("_")
    ]

    # Filter out attributes that do not end with a single underscore
    result = [
        attr
        for attr in filtered_attributes
        if attr.endswith("_") and not attr.endswith("__")
    ]

    return result


def check_random_state(seed):
    """
    Modified version of sklearn's check_random_state using np.random.Generator.
    This is based on the implementation of check_random_state of sciktilearn:
    https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/utils/validation.py#L1488

    Parameters
    ----------
    seed : None, int or Generator
        If seed is None, return the RandomState singleton used by np.random.
        If seed is an int, return a new RandomState instance seeded with seed.
        If seed is already a Generator instance, return it.
        If seed is a RandomState instance, raise an exception.
        Otherwise raise ValueError.

    Returns
    -------
    :class:`numpy:numpy.random.Generator`
        The random state object based on `seed` parameter.

    Examples
    --------
    >>> from sklearn.utils.validation import check_random_state
    >>> random_state = check_random_state(42)
    """
    if seed is None or seed is np.random:
        return np.random.default_rng()
    if isinstance(seed, numbers.Integral):
        return np.random.default_rng(seed)
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, RandomState):
        raise ValueError(
            "numpy.random.RandomState is deprecated. Please use numpy.random.Generator "
            "instead by calling numpy.random.default_rng(seed). See "
            "https://numpy.org/doc/stable/reference/random/generator.html for details."
        )
    raise ValueError(
        f"{seed!r} cannot be used to seed a numpy.random.Generator instance"
    )


def seed_estimator(estimator, random_state=None):
    """
    Sets the random_state for a scikit-learn estimator and its components.

    This function inspects the estimator and any of its attributes, setting their
    `random_state` attribute to the provided value.

    Parameters
    ----------
    estimator : sklearn estimator
        The scikit-learn estimator to seed.
    random_state : int, Generator, or None, default=None
        The random state to set. If None, the estimator's random_state is not changed.

    Returns
    -------
    The seeded estimator object.
    """
    rng = check_random_state(random_state)
    # Set the random_state of the main estimator
    if hasattr(estimator, "random_state"):
        estimator.random_state = RandomState(rng.bit_generator)

    if hasattr(estimator, "__dict__"):
        for value in estimator.__dict__.values():
            if hasattr(value, "random_state"):
                value.random_state = RandomState(rng.bit_generator)

    return estimator


def check_statistical_test(statistical_test, test_frac=None):
    """
    Validates and returns a test statistic function.

    Parameters
    ----------
    statistical_test : str or callable
        If str, must be one of:

        - 'ttest': one-sample Student's t-test against a zero mean
          (:func:`scipy.stats.ttest_1samp`).
        - 'wilcoxon': Wilcoxon signed-rank test, non-parametric counterpart
          of the t-test (:func:`scipy.stats.wilcoxon`).
        - 'nb-ttest': Nadeau-Bengio t-test, a t-test whose variance is
          corrected for the dependence between cross-validation folds
          (:func:`~hidimstat.statistical_tools.nadeau_bengio_ttest`).
        - 'hrt': holdout randomization test, folds combined with a Bonferroni
          correction
          (:func:`~hidimstat.statistical_tools.holdout_randomization_test`).

        When specified with a string, all tests are one-sided ('greater'). If
        callable, must be a function that can be used as a test statistic.
    test_frac : float, optional
        The fraction of data used for testing in the Nadeau-Bengio t-test.

    Returns
    -------
    callable
        A function that can be used as a test statistic.
        For string inputs, returns a partial function of either ttest_1samp or wilcoxon.
        For callable inputs, returns the input function.

    Raises
    ------
    ValueError
        If test is a string but not one of the supported test names ('ttest',
        'wilcoxon', 'nb-ttest', 'hrt').
    ValueError
        If test is neither a string nor a callable.
    """
    if isinstance(statistical_test, str):
        if statistical_test == "ttest":
            return partial(
                ttest_1samp, popmean=0, alternative="greater", axis=1
            )
        elif statistical_test == "wilcoxon":
            return partial(wilcoxon, alternative="greater", axis=1)
        elif statistical_test == "nb-ttest":
            return partial(
                nadeau_bengio_ttest,
                popmean=0,
                test_frac=test_frac,
                alternative="greater",
            )
        elif statistical_test == "hrt":
            return holdout_randomization_test
        else:
            raise ValueError(f"the test '{statistical_test}' is not supported")
    elif callable(statistical_test):
        return statistical_test
    else:
        raise ValueError(
            f"Unsupported value for 'statistical_test'."
            f"The provided argument was '{statistical_test}'. "
            f"Please choose from the following valid options: "
            f"string values ('ttest', 'wilcoxon', 'nb-ttest', 'hrt') "
            f"or a custom callable function with a `scipy.stats` API-compatible signature."
        )


def check_scoring(estimator=None, scoring=None):
    """
    Determine sklearn-compatible scorer from user options.
    A TypeError will be thrown if the estimator cannot be scored.

    Parameters
    ----------
    estimator: sklearn-compatible estimator, default=None
        The estimator that will be used for predictions. If no scoring is explicitly
        provided, the scorer will be set to "log_loss" for classifiers, and
        "mean_squared_error" for regressors.
    scoring: str, callable, default=None
        Sklearn-comptabile scorer to use.

    Returns
    -------
    scoring : callable
        A scorer callable object / function with signature ``scorer(estimator, X, y)``.
    """
    if isinstance(scoring, str):
        if scoring == "log_loss":
            return get_scorer(
                make_scorer(log_loss, response_method="predict_proba")
            )
        if scoring == "mean_squared_error":
            return get_scorer(make_scorer(mean_squared_error))
        return get_scorer(scoring)
    elif callable(scoring):
        return get_scorer(scoring)
    elif scoring is None:
        if estimator is not None:
            if is_classifier(estimator):
                return get_scorer(
                    make_scorer(log_loss, response_method="predict_proba")
                )
            elif is_regressor(estimator):
                return get_scorer(
                    make_scorer(mean_squared_error, response_method="predict")
                )
            else:
                raise TypeError(
                    f"Estimator {estimator} should be one of two types "
                    "'classifier' or 'regressor'."
                )
        else:
            raise ValueError(
                "No scoring nor estimator was passed to the method."
            )


def check_loss_method_parameter(scoring, method, loss):
    """Check values of method and loss parameters in regard to scoring parameter."""
    if scoring is None and (method is not None or loss is not None):
        warnings.warn(
            "Parameters 'method' and 'loss' are deprecated,"
            "and will be removed in v0.6.0. Please use 'scoring' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if method is not None and check_vim_predict_method(method) is not None:
            if method == "predict_proba":
                return log_loss
            elif method == "predict":
                return mean_squared_error
            else:
                raise ValueError(
                    r"Only 'predict' and 'predict_proba' are supported."
                )
        elif loss is not None:
            # Verify that loss is a sklearn metric.
            module = getattr(loss, "__module__", None)
            if hasattr(module, "startswith") and module.startswith(
                "sklearn.metrics."
            ):
                return loss
            else:
                raise ValueError(f"The loss {loss} is not a 'sklearn.metrics'")
    return scoring


def find_stack_level() -> int:
    """
    Find the first place in the stack that is not inside hidimstat
    (tests notwithstanding).

    Originally based on the pandas codebase.
    https://github.com/pandas-dev/pandas/tree/main/pandas/util/_exceptions.py#L37
    and its adaptation in nilearn
    https://github.com/nilearn/nilearn/blob/3a71575a67ea5cd252142c05b7e784b590b6d4f5/nilearn/_utils/logger.py#L162
    """
    pkg_dir = Path(hd.__file__).parent

    # list of stack frames to skip
    skip_list = [
        Path("sklearn") / "utils" / "_set_output.py",
        Path("sklearn") / "base.py",
        Path("joblib") / "memory.py",
        Path("joblib") / "parallel.py",
    ]

    # https://stackoverflow.com/questions/17407119/python-inspect-stack-is-slow
    frame = inspect.currentframe()
    try:
        n = 0
        while frame:
            filename = inspect.getfile(frame)

            is_test_file = Path(filename).name.startswith("test_")

            in_hidimstat_code = filename.startswith(str(pkg_dir))
            skip = any(str(x) in filename for x in skip_list)
            if (not in_hidimstat_code and not skip) or is_test_file:
                break

            frame = frame.f_back

            n += 1

    finally:
        # See note in
        # https://docs.python.org/3/library/inspect.html#inspect.Traceback
        del frame
    return n


def _one_level_deeper() -> int:
    """Use for testing find_stack_level.

    Needs to be in a module that does not start with 'test'
    """
    return find_stack_level()
