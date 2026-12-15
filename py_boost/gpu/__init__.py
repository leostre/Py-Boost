"""Contains the core functions and classes."""

from importlib import import_module

from .boosting import GradientBoosting


_MDOB_MODULES = {
    "MDOB": ".mdob",
    "MDOBSepAlpha": ".mdob",
    "MDOBSeq": ".mdob_seq",
    "DataClusterMDOB": ".mdob_multibranch",
    "RealMDOB_staged": ".mdob_multibranch",
}


def __getattr__(name):
    # HistoryBasedBoostingModel needs py_boost.GradientBoosting after package init.
    if name not in _MDOB_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_MDOB_MODULES[name], __name__), name)
