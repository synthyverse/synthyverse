from __future__ import annotations
import os, sys
from datetime import date

# --- Make package importable during the build ---
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..", "..")))

project = "synthyverse"
author = "Jim Achterberg, Saif Ul Islam, Zia Ur Rehman"
copyright = f"{date.today().year}, {author}"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_autodoc_typehints",
    "sphinxcontrib.mermaid",
]

# Theme
html_theme = "furo"
html_static_path = ["_static"]
templates_path = ["_templates"]
exclude_patterns = ["api/generated/**"]

# Logo - path relative to conf.py
html_logo = "_static/logo.png"

# MyST Markdown
myst_enable_extensions = ["deflist", "colon_fence", "substitution", "linkify"]

# Autosummary / Autodoc
# Curated API docs only: do not generate autosummary stub pages.
autosummary_generate = False
autodoc_default_options = {
    "members": True,
    "inherited-members": True,
    "show-inheritance": True,
}
# Put type hints into the docs text, not the function signature
autodoc_typehints = "description"
typehints_fully_qualified = False

# Napoleon: prefer Google style
napoleon_google_docstring = True
napoleon_numpy_docstring = False  # <- keep False to avoid mixed parsing
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_include_init_with_doc = False
napoleon_attr_annotations = True

# External imports used by the package. Keep this aligned with pyproject.toml
# and import-package names used by the code.
autodoc_mock_imports = [
    "pandas",
    "psutil",
    "numpy",
    "sklearn",
    "torch",
    "torch_ema",
    "torchdiffeq",
    "tabpfn",
    "sdm",
    "scipy",
    "tqdm",
    "matplotlib",
    "seaborn",
    "joblib",
    "numba",
    "xgboost",
    "ctgan",
    "arfpy",
    "einops",
    "imblearn",
    "xgb_diffusion",
]

# Cross-refs to other package docs: potentially to be added later


def add_registry_name_to_class_docstring(app, what, name, obj, options, lines):
    if what != "class":
        return

    module_name = getattr(obj, "__module__", "")
    is_synthyverse_registry_class = module_name.startswith(
        ("synthyverse.generators.", "synthyverse.evaluation.")
    )
    registry_name = getattr(obj, "name", None)

    if is_synthyverse_registry_class and isinstance(registry_name, str):
        lines[:0] = [f"**Registry name:** ``{registry_name}``", ""]


def setup(app):
    app.connect("autodoc-process-docstring", add_registry_name_to_class_docstring)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
