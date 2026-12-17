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

To illustrate PDP, we generate two independent features :math:`X_1` and
:math:`X_2`, and a target that depends on both:
:math:`y = X_1^2 + X_2 + \varepsilon`. A random forest is trained on this
data, and we look at the PDP of the first feature, :math:`X_1`:

.. plot::
    :context: close-figs

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from hidimstat.visualization import PDP

    generator = np.random.default_rng(42)
    X = pd.DataFrame(generator.uniform(-1, 1, (200, 2)), columns=["X1", "X2"])
    y = X["X1"] ** 2 + X["X2"] + generator.normal(0, 0.1, 200)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    model = RandomForestRegressor(random_state=42).fit(X_train, y_train)

    pdp = PDP(model, feature_names=X.columns)
    pdp_axes = pdp.plot(X_test.to_numpy(), features=0)

As expected, the curve is a parabola showing that PDP recovers
the quadratic effect of :math:`X_1`. Since the features are
independent, averaging over the other feature does not create
unrealistic samples, and the PDP can be read as the effect of
:math:`X_1` on the prediction.
You can find :ref:`another example <sphx_glr_generated_gallery_examples_plot_partial_dependency_plot.py>`
in our Examples Gallery.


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
* **Mixed effects**: When :math:`X^j` is correlated with other features, the
  model may use it as a proxy for them. An analysis could wrongly conclude
  that :math:`X_2` directly drives the target. The resulting curve mixes the
  effect of the feature with that of its correlated neighbors and with
  out-of-distribution artifacts.
* **Reliability**: The PDP may be unreliable in low-density regions, which is
  why the library also plots the marginal distribution of the feature in a
  strip on top of the PDP curve.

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

To illustrate ALE, we generate two strongly correlated features
:math:`X_1` and :math:`X_2`, where the target depends only on :math:`X_1`
(:math:`y = X_1^2 + \varepsilon`):

.. plot::
    :context: close-figs

    from hidimstat.visualization import ALE

    X1 = generator.uniform(-1, 1, 200)
    X2 = X1 + generator.normal(0, 0.1, 200)  # strongly correlated with X1
    y = X1**2 + generator.normal(0, 0.05, 200)
    X = pd.DataFrame({"X1": X1, "X2": X2})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    model = RandomForestRegressor(max_features="sqrt", random_state=42)
    model = model.fit(X_train, y_train)

    ale = ALE(model, feature_names=X.columns)
    ale_axes = ale.plot(
        X_test, features=1, grid_resolution=100, confidence_level=0
    )

Here, ``grid_resolution`` controls the number of bins :math:`K`, and
``confidence_level`` the level of the confidence band.
Since :math:`y` does not depend directly on :math:`X_2`,
the ALE of :math:`X_2` is almost flat around zero: it
isolates the direct contribution of :math:`X_2` by blocking the effect of
:math:`X_1`. Note that ALE curves are centered, so their vertical scale differs
from the PDP plotted on the same data by the mean prediction. Local effects are estimated in regions
that depend on the data, so the ALE of a feature in sparsely populated
regions of the space should be interpreted with caution, which is why the
marginal distribution is also plotted for ALE. You can find
a :ref:`comparison of PDP and ALE <sphx_glr_generated_gallery_examples_plot_comparison_pdp_ale.py>`
in our Examples Gallery.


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

References
----------
.. footbibliography::
