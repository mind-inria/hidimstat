import inspect
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
import yaml

from hidimstat import __version__


def linkcode_resolve(domain, info):
    """Determine the URL corresponding lines of code in the GitHub repository."""
    if domain != "py":
        return None
    if not info["module"]:
        return None

    try:
        module_name = info["module"]
        fullname = info["fullname"]
        submod = sys.modules.get(module_name)
        if submod is None:
            return None

        obj = submod
        for part in fullname.split("."):
            try:
                obj = getattr(obj, part)
            except AttributeError:
                return None

        fn = inspect.getsourcefile(obj)
        source, lineno = inspect.getsourcelines(obj)
        fn = os.path.relpath(fn, start=os.path.dirname(__file__))

        # Adjust if project inside src folder
        if fn.startswith("../../src"):
            fn = fn[len("../../src/") :]

        return f"https://github.com/mind-inria/hidimstat/blob/main/src/{fn}#L{lineno}-L{lineno + len(source) - 1}"
    except Exception:
        return None


sys.path.insert(0, os.path.abspath("."))


# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "HiDimStat"
copyright = "2025, The hidimstat developers"
author = "The hidimstat developers"
release = __version__
# Version for the documentation switcher dropdown. We extract the nearest git
# tag (e.g. "0.3.1") rather than using setuptools_scm which appends commit
# info (e.g. "0.3.2.dev2+g..."). If HEAD is past the tag, append ".dev".
_git_describe = subprocess.run(
    ["git", "describe", "--tags"],
    capture_output=True,
    text=True,
).stdout.strip()
_tag_match = re.match(r"v?(\d+\.\d+\.\d+)(.*)", _git_describe)
if _tag_match:
    _version_match = _tag_match.group(1)
    if _tag_match.group(2):  # commits after tag
        _version_match += ".dev"
else:
    _version_match = release

git_root_url = "https://github.com/mind-inria/hidimstat"


# Filter out warnings in child processes (e.g. joblib/loky workers),
# which do not inherit the filters above but do read PYTHONWARNINGS.
# PYTHONWARNINGS does not support regexes:
# each message is a literal, case-insensitive prefix of the warning message.
_child_warning_filters = [
    "ignore:Objective did not converge:UserWarning",
    "ignore:The equi-correlated matrix for knockoffs:UserWarning",
    "ignore:Gram matrix was provided:UserWarning",
]
os.environ["PYTHONWARNINGS"] = ",".join(
    filter(None, [os.environ.get("PYTHONWARNINGS"), *_child_warning_filters])
)

# -- Copy files for docs --------------------------------------------------
#
# We avoid duplicating the information, but we do not use symlinks to be
# able to build the docs on Windows
shutil.copyfile("../../CHANGELOG.rst", "../src/whats_news/CHANGELOG.rst")

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration


# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "matplotlib.sphinxext.plot_directive",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinxcontrib.bibtex",
    "sphinx.ext.mathjax",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
    "sphinx_prompt",
    "numpydoc",
    "sphinx.ext.linkcode",  # use the function linkcode_resolve for the definition of the link
    "sphinx_copybutton",
]

# --changelog PR references --------------------------------------------------
extlinks = {
    "gh": (f"{git_root_url}/issues/%s", "#%s"),
}
# -- contributor link targets (from CITATION.cff) ----------------------------
_citation_path = Path(__file__).parent / ".." / ".." / "CITATION.cff"
if _citation_path.exists():
    with open(_citation_path) as _f:
        _citation = yaml.safe_load(_f)
    rst_epilog = "\n".join(
        f".. _{author['given-names']} {author['family-names']}: {author['website']}"
        for author in _citation.get("authors", [])
        if "website" in author
    )

# Specify how to identify the prompt when copying a code snippet
# We want avoid the copy button to only take
# the first line of a multiline input.
copybutton_prompt_text = (
    r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
)
copybutton_prompt_is_regexp = True
copybutton_exclude = "style"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["../tools/_templates"]
# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This patterns also effect to html_static_path and html_extra_path
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# The language for content autogenerated by Sphinx. Refer to documentation
# for a list of supported languages.
#
# This is also used if you do content translation via gettext catalogs.
# Usually you set "language" from the command line for these cases.
language = "en"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["../tools/_static"]
html_logo = "./_static/logo.png"
# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "pydata_sphinx_theme"
# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": git_root_url,
            "icon": "fa-brands fa-github",
        },
    ],
    "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
    "header_links_before_dropdown": 4,
    "pygments_light_style": "sas",
    "pygments_dark_style": "monokai",
    "switcher": {
        "json_url": (
            "https://raw.githubusercontent.com/mind-inria/hidimstat/refs/heads/main/docs/tools/version.json"
        ),
        "version_match": _version_match,
    },
}

html_title = "HiDimStat"
html_context = {
    "display_github": True,  # Integrate GitHub
    "github_repo": "hidimstat",
}


# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
source_suffix = {".rst": "restructuredtext"}

# sphinxcontrib-bibtex
bibtex_bibfiles = ["../tools/references.bib"]
bibtex_style = "unsrt"
bibtex_reference_style = "author_year"
bibtex_footbibliography_header = ""


# -- Options for autodoc / autosummary ----------------------------------------
# generate autosummary even if no references
autosummary_generate = True

# -- Options for Numpydoc ----------------------------------------------------
# https://numpydoc.readthedocs.io/en/latest/install.html
numpydoc_show_class_members = False

# -- Options for autodoc ----------------------------------------------------
autodoc_default_options = {
    "inherited-members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}


# -- Options for gallery ----------------------------------------------------
# Generate the plots for the gallery
matplotlib.use("agg")
sphinx_gallery_conf = {
    "examples_dirs": ["../../examples"],
    "gallery_dirs": ["./generated/gallery/examples"],
    "plot_gallery": "True",
    "thumbnail_size": (160, 112),
    "min_reported_time": 1.0,
    "abort_on_example_error": False,
    "image_scrapers": ("matplotlib",),
    "doc_module": "hidimstat",
    "backreferences_dir": "./generated/gallery/backreference/",
    "parallel": False,
    "show_memory": True,  # can't show memory if it's in parallel
    "reset_modules": ("matplotlib", "seaborn"),
    "reference_url": {
        # The module we locally document (so, hidimstat) uses None
        "hidimstat": None,
        # We don't specify the other modules as we use the intershpinx ext.
        # See https://sphinx-gallery.github.io/stable/configuration.html#link-to-documentation
    },
    "remove_config_comments": True,
}

# -- Options for plot directive ----------------------------------------------
plot_include_source = True  # show the code next to the figure
plot_html_show_source_link = False
plot_formats = [("png", 150)]
plot_pre_code = (
    "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt"
)


# -- Intersphinx configuration -----------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "joblib": ("https://joblib.readthedocs.io/en/latest", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "seaborn": ("https://seaborn.pydata.org/", None),
}


linkcheck_ignore = [
    # A lot of link DOI "fail" - false positives: easier to ignore them
    r"https://doi.org/.*",
    r"./generated/gallery/examples/.*",
    r"../generated/gallery/examples/.*",
    r"https://github.com/*",
]

nitpick_ignore = [
    # Found here
    # https://stackoverflow.com/questions/11417221/sphinx-autodoc-gives-warning-pyclass-reference-target-not-found-type-warning
    ("py:class", "type"),
    ("py:class", "callable"),
]
