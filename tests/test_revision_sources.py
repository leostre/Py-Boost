"""Check the revision package without executing its GPU entry point."""
import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
MANIFEST = ROOT / "docs/research/source_manifest.json"


def test_revision_imports_have_registered_sources():
    runner = ast.parse((EXPERIMENTS / "revision_runner.py").read_text(encoding="utf-8"))
    imports = {
        node.module.replace(".", "/") + ".py"
        for node in ast.walk(runner)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("experiments.")
    }
    registered = set(json.loads(MANIFEST.read_bytes())["files"])
    assert imports
    assert not imports - registered
    missing = sorted(name for name in registered if not (ROOT / name).is_file())
    assert not missing


def test_configured_revision_phase_has_a_handler():
    phase = json.loads((EXPERIMENTS / "revision_config.json").read_bytes())["phase"]
    runner = ast.parse((EXPERIMENTS / "revision_runner.py").read_text(encoding="utf-8"))
    for node in ast.walk(runner):
        if not isinstance(node, ast.Compare) or not isinstance(node.left, ast.Subscript):
            continue
        key = node.left.slice
        if not isinstance(key, ast.Constant) or key.value != "phase":
            continue
        value = node.comparators[0]
        if isinstance(node.ops[0], ast.Eq) and isinstance(value, ast.Constant) and value.value == phase:
            return
        if isinstance(node.ops[0], ast.In) and isinstance(value, (ast.Tuple, ast.List)):
            if any(isinstance(item, ast.Constant) and item.value == phase for item in value.elts):
                return
    raise AssertionError(f"No revision runner dispatch for {phase!r}")
