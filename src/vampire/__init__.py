import os
from importlib.metadata import PackageNotFoundError, version as _pkg_version

# Polars uses a Rust Rayon thread pool that is not fork-safe. Setting this
# before any submodule import ensures polars sees it at initialization time.
os.environ.setdefault("POLARS_MAX_THREADS", "1")

try:
    __version__ = _pkg_version("vampire-tr")
except PackageNotFoundError:  # pragma: no cover - uninstalled source tree
    from ._core import core_version as _core_version

    __version__ = _core_version()

from . import scan
from . import anno
from . import datasets

__all__ = [
    "__version__",
    "scan",
    "anno",
    "datasets",
]
