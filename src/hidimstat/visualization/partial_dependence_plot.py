from copy import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import partial_dependence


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
        if isinstance(features, int):
            feature_ids = [features]
            plotting_func = self._plot_1d
        elif isinstance(features, list):
            if len(features) > 2:
                raise ValueError("Only 1D and 2D PDP plots are supported")
            else:
                feature_ids = copy(features)
                plotting_func = self._plot_2d

        if self.feature_names is not None:
            feature_names = [self.feature_names[idx] for idx in feature_ids]
        else:
            feature_names = [f"X{idx}" for idx in feature_ids]

        partial_dep = partial_dependence(self.estimator, X, features=features)
        return plotting_func(
            X, partial_dep, feature_ids, feature_names, cmap=cmap, **kwargs
        )

    @staticmethod
    def _plot_1d(
        X, partial_dep, feature_ids, feature_names, cmap=None, **kwargs
    ):
        """Plot the Partial Dependence Plot for a single feature."""
        del cmap  # only there for API compatibility
        _, axes = plt.subplots(2, 1, height_ratios=[0.2, 1])
        ax = axes[0]

        if isinstance(X, pd.DataFrame):
            column_to_plot = X.loc[:, feature_names]
        else:
            column_to_plot = X[:, feature_ids[0]]

        sns.kdeplot(column_to_plot, ax=ax, legend=False, fill=True)
        sns.rugplot(column_to_plot, ax=ax, height=0.25, legend=False)
        sns.despine(ax=ax, left=True)
        # Plot partial dependence
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.xaxis.set_ticks([])
        ax.yaxis.set_visible(False)

        ax = axes[1]
        sns.lineplot(
            x=partial_dep["grid_values"][0],
            y=partial_dep["average"][0],
            **kwargs,
        )
        ax.set_xlabel(feature_names[0])
        ax.set_ylabel("Partial Dependence")
        sns.despine(ax=ax)
        plt.tight_layout()
        return axes

    @staticmethod
    def _plot_2d(
        X, partial_dep, feature_ids, feature_names, cmap="viridis", **kwargs
    ):
        """Plot the Partial Dependence Plot for two features."""
        x = partial_dep["grid_values"][0]
        y = partial_dep["grid_values"][1]
        z = partial_dep["average"][0]

        xx, yy = np.meshgrid(x, y, indexing="ij")

        _, axes = plt.subplots(
            2, 2, figsize=(8, 6), height_ratios=[0.2, 1], width_ratios=[1, 0.2]
        )
        ax = axes[1, 0]
        contour = ax.contour(xx, yy, z, cmap=cmap, **kwargs)
        ax.set_xlabel(feature_names[0])
        ax.set_ylabel(feature_names[1])
        ax.clabel(contour, inline=True, fontsize=10)
        sns.despine(ax=ax)

        ax = axes[0, 0]
        if isinstance(X, pd.DataFrame):
            col_x_to_plot = X.loc[:, feature_names[0]]
        else:
            col_x_to_plot = X[:, feature_ids[0]]
        sns.kdeplot(col_x_to_plot, ax=ax, legend=False, fill=True)
        sns.rugplot(col_x_to_plot, ax=ax, height=0.25, legend=False)
        sns.despine(ax=ax)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.xaxis.set_ticks([])
        ax.yaxis.set_visible(False)

        ax = axes[1, 1]
        if isinstance(X, pd.DataFrame):
            col_y_to_plot = X.loc[:, feature_names[1]]
        else:
            col_y_to_plot = X[:, feature_ids[1]]
        sns.kdeplot(y=col_y_to_plot, ax=ax, legend=False, fill=True)
        sns.rugplot(y=col_y_to_plot, ax=ax, height=0.25, legend=False)
        sns.despine(ax=ax)
        ax.spines["bottom"].set_visible(False)
        ax.yaxis.set_ticks([])
        ax.xaxis.set_visible(False)

        axes[0, 1].remove()
        plt.tight_layout()
        return axes
