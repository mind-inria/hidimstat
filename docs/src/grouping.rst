.. _grouping:


Measuring the importance of feature groups
==========================================

Why measure importance per group?
---------------------------------

Strongly correlated features can each receive a low conditional importance, even
when they are highly predictive together, because each one can largely be
replaced by the others.
For a group :math:`G`, the question becomes whether the features of :math:`G`
bring information on top of the features outside :math:`G`. The corresponding
null hypothesis is that the target is independent of :math:`X^G` given
:math:`X^{-G}`. Grouping therefore helps when redundant features are placed in
the same group. A group whose information is also carried by features outside of
it can still receive a low importance.

Groups can come from prior knowledge, such as measurements of the same object or
genes of a pathway, see :footcite:t:`Chamma_AAAI2024`.

We illustrate this on the Iris dataset, to which we add a spurious feature built
from the petal measurements and some noise:

    >>> import numpy as np
    >>> from sklearn.datasets import load_iris
    >>>
    >>> X, y = load_iris(return_X_y=True)
    >>> rng = np.random.default_rng(0)
    >>> spurious = X[:, 2] + X[:, 3]
    >>> spurious += rng.normal(size=X.shape[0], scale=np.std(spurious) / 2)
    >>> X = np.column_stack([X, spurious])

Defining the groups
-------------------

Groups are passed through the ``feature_groups`` parameter, a dictionary that
maps each group name to the list of its columns. Use column indices when ``X``
is a NumPy array, and column names when it is a pandas DataFrame:

    >>> feature_groups = {"sepal": [0, 1], "petal": [2, 3, 4]}

If ``feature_groups`` is ``None``, each feature forms its own group. This is used
as follows:

    >>> from sklearn.linear_model import LogisticRegression
    >>> from sklearn.model_selection import KFold
    >>> from hidimstat import CFICV
    >>>
    >>> cv = KFold(n_splits=5, shuffle=True, random_state=0)
    >>> cfi = CFICV(
    ...     estimators=LogisticRegression(max_iter=1000),
    ...     cv=cv,
    ...     scoring="log_loss",
    ...     feature_groups=feature_groups,
    ...     random_state=0,
    ... )
    >>> importances = cfi.fit_importance(X, y)
    >>> importances.shape  # (n_groups, n_folds)

The conclusion to the variable importance scores
applies to the group as a whole: a significant group does not
imply that each of its features is important.

Other group importance methods
------------------------------

The ``feature_groups`` parameter is shared by the perturbation-based methods,
such as :class:`hidimstat.PFI` and :class:`hidimstat.LOCO`, and their
cross-validated versions. They answer different questions:
:ref:`PFI <permutation_feature_importance>` permutes a group independently of
the other features, which breaks the dependence between groups and can give
importance to features that are only correlated with predictive ones
:footcite:p:`Hooker2021ExtrapolationPFI`.
:ref:`LOCO <leave_one_covariate_out>` instead refits the model without the group.

Choosing the groups
-------------------

Groups should be defined without looking at the target on the test data,
otherwise the p-values may no longer be valid. Ideally, strongly correlated
features belong to the same group. When no natural grouping exists, groups can
be learned by clustering the features.

.. seealso::

   * :ref:`Inference in high dimension <high_dimension>`, for clustering-based
     grouping

.. topic:: **Full example**

    See the following example for a full file running the analysis:
    :ref:`sphx_glr_generated_gallery_examples_plot_importance_classification_iris.py`


References
----------
.. footbibliography::
