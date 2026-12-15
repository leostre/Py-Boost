"""Keep the archived workers' absolute experiments imports local to their tests."""
from contextlib import contextmanager
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / 'contracts'
NATIVE = ROOT / 'native_source'
if not (NATIVE / 'experiments').is_dir():
    NATIVE = ROOT.parents[1]  # Same publication fallback as budget_quality_worker.

# These tests use the frozen metric adapter, not the native training modules.
CONTRACT_TESTS = {
    'test_bank_selection.py', 'test_external_quality_core.py', 'test_mixed_quality_gate.py',
    'test_quality_audit.py', 'test_specialist_loss_core.py', 'test_tfm_bank_plan.py',
    'test_tfm_serving_core.py',
}
# The helpers also bind functions from experiments at module import time.
HELPERS = {'external_bank_core', 'external_quality_core', 'specialist_loss_core', 'tfm_serving_core'}
_modules = {}


def _detach_modules():
    return {name: sys.modules.pop(name) for name in tuple(sys.modules)
            if name in HELPERS or name == 'experiments' or name.startswith('experiments.')}


@contextmanager
def _worker_imports(path):
    root = CONTRACTS if path.name in CONTRACT_TESTS else NATIVE
    saved_path = sys.path
    saved_modules = _detach_modules()
    try:
        sys.path = [str(root), *saved_path]
        sys.modules.update(_modules.get(root, {}))
        yield
    finally:
        # Preserve class identity between collection and lazy imports in the worker.
        _modules[root] = _detach_modules()
        sys.modules.update(saved_modules)
        sys.path = saved_path


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    if isinstance(collector, pytest.Module):
        with _worker_imports(collector.path):
            yield
    else:
        yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    # pytest dispatches this hook globally, even for sibling test directories.
    if item.path.parent == ROOT / 'tests':
        with _worker_imports(item.path):
            yield
    else:
        yield
