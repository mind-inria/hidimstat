================================
Version 0.6.0 (under dev)
================================

..
    Changelog entry format:

    - :bdg-<color>:`Category` Description (:gh:`PR_NUMBER` by `Author`_).

    Categories:
      :bdg-success:`Feature`     new functionality
      :bdg-danger:`Fix`          bug fixes
      :bdg-primary:`Doc`         documentation, examples
      :bdg-warning:`API`         API changes, deprecations
      :bdg-secondary:`Maint`     CI, testing, maintenance, dependencies

Changes
-------

- :bdg-warning:`API` remove deprecated functional API (``cfi_importance()`` and the like) (:gh:`896` by `Marc Hulcelle`_).
- :bdg-warning:`API` removing deprecated ``loss`` and ``method`` parameters of ``BasePerturbation`` (sub)classes (:gh:`895` by `Marc Hulcelle`_).
- :bdg-warning:`API` swapping dimensions of ``pvalues_`` and ``importances_`` attributes of ``ModelXKnockoff``.
- :bdg-warning:`API` removed deprecated parameters of ``DesparsifiedLasso``, ``ModelXKnockoff``, and ``D0CRT`` (:gh:`897` by `Marc Hulcelle`_).
- :bdg-secondary:`Maint` adding scheduled weekly doc build (:gh:`903` by `Marc Hulcelle`_).
- :bdg-warning:`API` deprecating dimensions of pvalues parameter for quantile_aggregation method (:gh:`902` by `Marc Hulcelle`_).
- :bdg-danger:`Fix` fixing issue that disabled MultiTaskLasso support for ``model_x`` in ``DesparsifiedLasso`` (:gh:`904` by `Marc Hulcelle`_).
