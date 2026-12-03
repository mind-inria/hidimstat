.. _visualization:


Tools for visualization
=======================

Partial Dependence Plots (PDP) and Accumulated Local Effects (ALE) are
model-agnostic visualization tools. They show how the predictions of a fitted
model change when one feature of interest varies. Unlike
variable importance methods, which yield a global importance estimate per feature,
they describe the shape of the local effect of a feature on the target outcome.


Partial Dependence Plots (PDP)
------------------------------

Let :math:`\mu` be a fitted model, :math:`j` the feature of interest, and
:math:`X^{-j}` the remaining features. The partial dependence of :math:`\mu`
on feature :math:`j` at value :math:`x` is the prediction obtained when
feature :math:`j` is fixed to :math:`x` and the other features are averaged
over their marginal distribution:

.. math::
    \mathrm{PD}_j(x) = \mathbb{E}_{X^{-j}} \left[ \mu(X^j=x, X^{-j}) \right]
    = \int \mu(X^j=x, x^{-j}) \, d\mathbb{P}(x^{-j}).

In practice, the expectation is replaced by an empirical mean over the
:math:`n` samples of a dataset. For each value :math:`x` of a grid:

.. math::
    \widehat{\mathrm{PD}}_j(x) = \frac{1}{n} \sum_{i=1}^{n} \mu(x, x_i^{-j}).

Plotting :math:`\widehat{\mathrm{PD}}_j` against the grid gives the
PDP (:footcite:t:`friedman2001pdp`).


Using PDP with Hidimstat
------------------------

To illustrate PDP, we generate two strongly correlated features
:math:`X_1` and :math:`X_2`, where the target depends only on :math:`X_1`
(:math:`y = X_1^2 + \varepsilon`). A random forest is trained on this
data, and we look at the PDP of the second feature, :math:`X_2`::

    >>> import numpy as np
    >>> import pandas as pd
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from sklearn.model_selection import train_test_split
    >>> from hidimstat.visualization import PDP

    >>> generator = np.random.default_rng(92)
    >>> X1 = generator.uniform(-1, 1, 5000)
    >>> X2 = X1 + generator.normal(0, 0.1, 5000)  # strongly correlated with X1
    >>> y = X1**2 + generator.normal(0, 0.05, 200)
    >>> X = pd.DataFrame({"X1": X1, "X2": X2})

    >>> X_train, X_test, y_train, y_test = train_test_split(
    ...     X, y, test_size=0.3, random_state=92
    ... )
    >>> model = RandomForestRegressor(max_features="sqrt", random_state=92)
    >>> model = model.fit(X_train, y_train)

    >>> pdp = PDP(model, feature_names=X.columns)
    >>> pdp_axes = pdp.plot(X_test.to_numpy(), features=1)

.. figure:: /generated/gallery/examples/images/sphx_glr_plot_comparison_pdp_ale_002.png
    :width: 80%
    :align: center

    The PDP is displayed in the center, while the top strip displays
    the marginal distribution of :math:`X_2`

Since :math:`y` does not depend directly on :math:`X_2`, an ideal
interpretation should be a flat line. However, the PDP displays a pronounced
U-shaped curve for :math:`X_2`. The plotted curve covers the full range of values
for the feature. However, the PDP may be unreliable in low-density regions,
which is why the library also plots the marginal distribution on top.


Limitations of PDP
------------------

The PDP averages over the marginal distribution of :math:`X^{-j}`, which
implicitly assumes that feature :math:`j` is independent of the other features.
When this does not hold, two problems arise:

* **Extrapolation**: Setting :math:`X^j=x` for every sample creates
  combinations of values that are unlikely or impossible (for instance, a
  100 :math:`\mathrm{m}^2` apartment with 10 bedrooms). The model is then
  evaluated in regions of the feature space where it has seen no training data,
  and its predictions there are unreliable.
* **Mixed effects**: In our example, the model has learned that :math:`X_2`
  is a proxy of :math:`X_1`, so the PDP of :math:`X_2` is U-shaped. An analysis
  could wrongly conclude that :math:`X_2` directly drives the target. The
  resulting curve mixes the effect of the feature with that of its correlated
  neighbors and with out-of-distribution artifacts.

Averaging also hides heterogeneity: opposite effects across samples can
cancel out and yield a misleadingly flat PDP.


Accumulated Local Effects (ALE)
-------------------------------

Accumulated Local Effects, proposed in
:footcite:t:`apley2020accumulatedlocaleffects`, address the extrapolation issue
by relying on the conditional distribution of the other features. Instead of
predicting at an unrealistic point, ALE measures how the prediction changes
when feature :math:`j` varies locally, only among samples whose
:math:`X^j` is already close to that value. These local effects are then
accumulated.

Let :math:`z` be a value of feature :math:`j`. The local effect at
:math:`z` is the rate of change of the prediction with respect to
:math:`X^j`, :math:`\partial \mu(X) / \partial X^j`, evaluated only among
samples very close to :math:`z`. The other features are
averaged over their distribution given :math:`X^j = z`, so that only realistic
combinations of values are considered. Summing these local effects for
:math:`z` going from a lower bound :math:`z_0` of the support of :math:`X^j`
up to :math:`x` gives:

.. math::
    \mathrm{ALE}_j(x) = \int_{z_{0}}^{x}
    \mathbb{E}\left[ \frac{\partial \mu(X)}{\partial X^j} \,\middle|\, X^j = z \right] dz
    - c,

where :math:`c` is a constant such that
:math:`\mathbb{E}[\mathrm{ALE}_j(X^j)] = 0`.

For estimation, the range of :math:`X^j` is split into :math:`K` intervals
(bins) :math:`]z_{k-1}, z_k]` defined by quantiles. Let :math:`n_k` be the
number of samples in bin :math:`k`, and :math:`k(x)` the index of the bin
containing :math:`x`. The local effect in each bin is the average
finite difference of the prediction, obtained by moving each sample from one
edge of its bin to the other while keeping its other features unchanged:

.. math::
    \widehat{\mathrm{ALE}}_j(x) = \sum_{k=1}^{k(x)} \frac{1}{n_k}
    \sum_{i : x_i^j \in ]z_{k-1}, z_k]}
    \left[ \mu(z_k, x_i^{-j}) - \mu(z_{k-1}, x_i^{-j}) \right] - \hat{c}.

Because predictions are only compared for samples that are near each other,
the model is never evaluated far from the data. The resulting curve is
centered: it shows the effect relative to the average prediction.


Using ALE with Hidimstat
------------------------

Using the model trained above, we compute the ALE of :math:`X_2`::

    >>> from hidimstat.visualization import ALE

    >>> ale = ALE(model, feature_names=X.columns)
    >>> ale_axes = ale.plot(
    ...     X_test, features=1, grid_resolution=100, confidence_level=0
    ... )

.. figure:: /generated/gallery/examples/images/sphx_glr_plot_comparison_pdp_ale_003.png
    :width: 80%
    :align: center

    The ALE is displayed in the center, and the top strip displays
    the marginal distribution of :math:`X_2`

Here, ``grid_resolution`` controls the number of bins :math:`K`, and
``confidence_level`` the level of the confidence band.
In contrast to the PDP, the ALE of :math:`X_2` is almost flat around zero: it
isolates the direct contribution of :math:`X_2` by blocking the effect of
:math:`X_1`. Note that ALE curves are centered, so their vertical scale differs
from the PDP by the mean prediction. To compare both curves on the same scale,
shift one of the y-axes by this value. Local effects are estimated in regions
that depend on the data, so the ALE of a feature in sparsely populated
regions of the space should be interpreted with caution, which is why the
marginal distribution is also plotted for ALE.


Limitations of ALE
------------------

ALE is more robust to correlated features, but it has its own limitations:

* **Categorical features**: ALE accumulates differences along an ordered axis,
  which requires the feature values to be ordered and the differences between
  neighbors to be meaningful. For nominal categories there is no natural order.
  :footcite:t:`apley2020accumulatedlocaleffects` suggest ordering categories by
  the similarity of the distributions of the other features, but the result
  depends on this arbitrary choice, and the notion of "local" change is less
  interpretable. Categories with few samples also yield unstable estimates.
  PDP is more natural in this case as it simply evaluates each category.
* **Binning sensitivity**: Results depend on the number of bins. Too few bins
  smooth out the effect, while too many leave sparse bins with noisy estimates.

You can see the :ref:`full example <sphx_glr_auto_examples_plot_comparison_pdp_ale.py>`
in the Examples Gallery.

References
----------
.. footbibliography::
