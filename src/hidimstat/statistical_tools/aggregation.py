import warnings

import numpy as np


def quantile_aggregation(pvals, gamma=0.5, adaptive=False):
    """
    Implements the quantile aggregation method for p-values.

    This method is based on :footcite:t:meinshausen2009pvalues.

    The function aggregates multiple p-values into a single p-value while controlling
    the family-wise error rate. It supports both fixed and adaptive quantile aggregation.

    Parameters
    ----------
    pvals : ndarray of shape (n_repeats, n_pvalues)
        Matrix of p-values to aggregate. Each row represents a sampling instance
        and each column a hypothesis test.

        .. deprecated: 0.6.0
            The dimensions of the input (n_repeats, n_pvalues) is deprecated,
            and dimensions will be swapped in 0.7.0 for global API consistency.
    gamma : float, default=0.5
        Quantile level for aggregation. Must be in range (0,1].
    adaptive : bool, default=False
        If True, uses adaptive quantile aggregation which optimizes over multiple gamma values.
        If False, uses fixed quantile aggregation with the provided gamma value.

    Returns
    -------
    ndarray of shape (n_pvalues,)
        Vector of aggregated p-values, one for each hypothesis test.

    References
    ----------
    .. footbibliography::

    Notes
    -----
    The aggregated p-values are guaranteed to be valid p-values in [0,1].
    When adaptive=True, gamma is treated as the minimum gamma value to consider.
    """
    # Parameter checks
    if not isinstance(pvals, np.ndarray):
        raise TypeError("'pvals' needs to be a np.ndarray.")
    elif pvals.ndim != 2:
        raise ValueError("'pvals' needs to be of dimension 2.")
    if gamma <= 0 or gamma > 1:
        raise ValueError("gamma should be between 0 and 1.")

    warnings.warn(
        "The dimensions of the input (n_repeats, n_pvalues) is deprecated"
        ", and dimensions will be swapped in 0.7.0.",
        DeprecationWarning,
        stacklevel=2,
    )

    if adaptive:
        return _adaptive_quantile_aggregation(pvals, gamma)
    else:
        return _fixed_quantile_aggregation(pvals, gamma)


def _fixed_quantile_aggregation(pvals, gamma=0.5):
    """
    Quantile aggregation function

    For more details, see footcite:t:meinshausen2009pvalues

    Parameters
    ----------
    pvals : 2D ndarray (n_repeats, n_pvalues)
        p-value

    gamma : float
        Percentile value used for aggregation.

    Returns
    -------
    pvalue aggregate: 1D ndarray (n_pvalues,)
        Vector of aggregated p-values

    References
    ----------
    .. footbibliography::
    """
    # equation 2.2 of meinshausen2009pvalues
    converted_score = np.quantile(pvals, q=gamma, axis=0) / gamma
    return np.minimum(1, converted_score)


def _adaptive_quantile_aggregation(pvals, gamma_min=0.05):
    """
    Adaptive version of quantile aggregation method

    For more details, see footcite:t:meinshausen2009pvalues

    Parameters
    ----------
    pvals : 2D ndarray (n_repeats, n_pvalues)
        p-value
    gamma_min : float, default=0.05
        Minimum percentile value for adaptive aggregation

    Returns
    -------
    pvalue aggregate: 1D ndarray (n_pvalues,)
        Vector of aggregated p-values

    References
    ----------
    .. footbibliography::
    """
    n_iter, _ = pvals.shape

    n_min = int(np.floor(gamma_min * n_iter))
    ordered_pval = np.sort(pvals, axis=0)[n_min:]
    # calculation of the pvalue / quantile (=j/m)
    # see equation 2.2 of `meinshausen2009p`
    P = (
        np.min(
            ordered_pval / np.arange(n_min, n_iter, 1).reshape(-1, 1), axis=0
        )
        * n_iter
    )
    # see equation 2.3 of `meinshausen2009p`
    pval_aggregate = np.minimum(1, (1 - np.log(gamma_min)) * P)
    return pval_aggregate
