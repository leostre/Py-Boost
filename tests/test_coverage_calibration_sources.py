"""Resolve the calibration protocol's local sources without an external archive."""
import ast
from pathlib import Path
import re
from urllib.parse import unquote


def test_portable_calibration_references():
    root = Path(__file__).resolve().parents[1]
    protocol = root / 'experiments/coverage_calibration_protocol.md'
    text = protocol.read_text(encoding='utf-8')
    hrefs = [ref for ref in re.findall(r'\]\(([^)]+)\)', text) if '://' not in ref]
    functions = {'a100_runner.py': 'make_partitions',
                 'tiny_residual_study.py': 'calibration_partition',
                 'output_calibration_core.py': 'fit_decision_shifts'}
    files, sections = set(), set()
    for href in hrefs:
        name, _, fragment = unquote(href).partition('#')
        path = (protocol.parent / name).resolve()
        assert root in path.parents and path.is_file(), href
        contents = path.read_text(encoding='utf-8')
        if path.name in functions:
            assert functions[path.name] in {
                node.name for node in ast.parse(contents).body if isinstance(node, ast.FunctionDef)}
            files.add(path.name)
        if path.name == 'coverage-calibration-sources.md':
            headings = re.findall(r'^## ([A-Za-z0-9_-]+)$', contents, re.MULTILINE)
            assert fragment and fragment in {title.lower() for title in headings}
            sections.add(fragment)
    assert files == set(functions)
    assert sections == {'h-lr4', 'provenance', 'selection_manifest',
                        'label_comparisons', 'diagnostics'}
