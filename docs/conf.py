"""Sphinx configuration for zaudit documentation."""

from __future__ import annotations

import zaudit

project = "zaudit"
author = "Richard Cheam"
copyright = "2026, Richard Cheam"
release = zaudit.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "fieldlist",
]
myst_heading_anchors = 3
myst_dmath_allow_labels = True

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_mock_imports = ["matplotlib"]

napoleon_numpy_docstring = True
napoleon_google_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}
intersphinx_timeout = 10

html_theme = "furo"
html_title = "zaudit"
html_static_path: list[str] = []

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "DOGFOOD_NOTE.md",
]
