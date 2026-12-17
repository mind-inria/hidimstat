import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.inspection import partial_dependence


def _plot_marginal(values, ax, vertical=False):
    """Plot the KDE and rug of a feature's marginal distribution."""
    data = {"y": values} if vertical else {"x": values}
    sns.kdeplot(**data, ax=ax, legend=False, fill=True)
    sns.rugplot(**data, ax=ax, height=0.25, legend=False)
    sns.despine(ax=ax, left=not vertical, bottom=vertical)
    if vertical:
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.xaxis.set_visible(False)
    else:
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.yaxis.set_visible(False)


class PDP:
    r"""
    Partial Dependence Plot (PDP) visualization. This class is based on
    `sklearn.inspection.partial_dependence` to compute the partial dependence
    values and provides methods to plot 1D and 2D PDPs. For each realization of a feature
    or pair of features :math:`x_S`, the partial dependence :math:`f_S(x_S)` is defined
    as :math:`f_S(x_S) = \mathbb{E}_{X_{-S}}[ f(x_S, X_{-S})]`,
    where :math:`X_{-S}` denotes all features except those in :math:`S`.

    Parameters
    ----------
    estimator : object
        A fitted scikit-learn estimator implementing `predict` or `predict_proba`.
    feature_names : list of str, optional
        Names of the features. If None, X0, X1, ... will be used.

    Methods
    -------
    plot(X, features, cmap="viridis", **kwargs)
        Plot the Partial Dependence Plot for the specified feature (1D) or pair of
        features (2D).
    """

    def __init__(self, estimator, feature_names=None):
        self.estimator = estimator
        self.feature_names = feature_names

    def plot(self, X, features, cmap="viridis", **kwargs):
        """
        Plot the Partial Dependence Plot for the specified feature (1D) or pair of
        features (2D). The marginal distribution of the feature(s) is also displayed.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data used to compute the partial dependence.
        features : int or list of int
            The feature index (for 1D PDP) or list of two feature indices (for 2D PDP).
        cmap : str, optional
            The colormap to use for the plot (only for 2D PDP). Default is "viridis".
        **kwargs : additional keyword arguments
            Additional keyword arguments passed to:
            - `sns.lineplot` for 1D PDP
            - `ax.contour` for 2D PDP
        """
        if isinstance(features, (int, np.integer)):
            feature_ids = [features]
        else:
            feature_ids = list(features)

        if len(feature_ids) not in (1, 2):
            raise ValueError("Only 1D and 2D PDP plots are supported")

        if self.feature_names is not None:
            feature_names = [self.feature_names[idx] for idx in feature_ids]
        else:
            feature_names = [f"X{idx}" for idx in feature_ids]

        pdp = partial_dependence(self.estimator, X, features=features)

        values = np.asarray(X)[:, feature_ids]
        if len(feature_ids) == 1:
            return self._plot_1d(values, pdp, feature_names, **kwargs)
        return self._plot_2d(values, pdp, feature_names, cmap=cmap, **kwargs)

    @staticmethod
    def _plot_1d(values, pdp, feature_names, cmap=None, **kwargs):
        """Plot the Partial Dependence Plot for a single feature."""
        del cmap  # only there for API compatibility
        _, axes = plt.subplots(2, 1, height_ratios=[0.2, 1], sharex=True)
        ax = axes[0]

        _plot_marginal(values[:, 0], ax=axes[0])
        """
        sns.kdeplot(X[:, feature_ids[0]], ax=ax, legend=False, fill=True)
        sns.rugplot(X[:, feature_ids[0]], ax=ax, height=0.25, legend=False)
        sns.despine(ax=ax, left=True)
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.yaxis.set_visible(False)
        """

        # Plot partial dependence
        ax = axes[1]
        low, high = pdp["grid_values"][0].min(), pdp["grid_values"][0].max()
        margin = (high - low) * 0.05
        sns.lineplot(x=pdp["grid_values"][0], y=pdp["average"][0], **kwargs)
        ax.set_xlabel(feature_names[0])
        ax.set_ylabel("Partial Dependence")
        ax.set_xlim(low - margin, high + margin)
        sns.despine(ax=ax)
        plt.tight_layout()
        return axes

    @staticmethod
    def _plot_2d(values, pdp, feature_names, cmap="viridis", **kwargs):
        """Plot the Partial Dependence Plot for two features."""
        xx, yy = np.meshgrid(*pdp["grid_values"], indexing="ij")

        fig, axes = plt.subplots(
            nrows=2,
            ncols=2,
            figsize=(8, 6),
            height_ratios=[0.2, 1],
            width_ratios=[1, 0.2],
            sharex=True,
            sharey=True,
        )

        ax = axes[1, 0]
        low_x, high_x = xx.min(), xx.max()
        low_y, high_y = yy.min(), yy.max()
        margin_x = (high_x - low_x) * 0.05
        margin_y = (high_y - low_y) * 0.05
        contour = ax.contour(xx, yy, pdp["average"][0], cmap=cmap, **kwargs)
        ax.set_xlabel(feature_names[0])
        ax.set_ylabel(feature_names[1])
        ax.clabel(contour, inline=True, fontsize=10)
        ax.set_xlim(low_x - margin_x, high_x + margin_x)
        ax.set_ylim(low_y - margin_y, high_y + margin_y)
        sns.despine(ax=ax)

        _plot_marginal(values[:, 0], axes[0, 0])
        _plot_marginal(values[:, 1], axes[1, 1], vertical=True)
        """ax = axes[0, 0]
        sns.kdeplot(X[:, feature_ids[0]], ax=ax, legend=False, fill=True)
        sns.rugplot(X[:, feature_ids[0]], ax=ax, height=0.25, legend=False)
        sns.despine(ax=ax, left=True)
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.yaxis.set_visible(False)

        ax = axes[1, 1]
        sns.kdeplot(y=X[:, feature_ids[1]], ax=ax, legend=False, fill=True)
        sns.rugplot(y=X[:, feature_ids[1]], ax=ax, height=0.25, legend=False)
        sns.despine(ax=ax, bottom=True)
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.xaxis.set_visible(False)"""

        axes[0, 1].remove()
        fig.tight_layout()
        return axes
