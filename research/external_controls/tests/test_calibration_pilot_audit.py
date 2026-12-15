"""Small sealed decisions, independent of any historical CSV or model fit."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from calibration_pilot_core import POLICIES, choose_model


@pytest.fixture
def audit():
    import audit_calibration_pilot
    return audit_calibration_pilot


def test_audit_loads_native_model_outside_metric_contracts(audit, monkeypatch):
    from budget_quality_worker import native_root
    from experiments import uniform_threshold_core as module

    assert Path(module.__file__).resolve().parent == native_root / 'experiments'
    monkeypatch.setattr(module.ThresholdModel, 'load', staticmethod(lambda path: path))
    assert audit.native_load('probe') == 'probe'


@pytest.fixture
def pilot(audit):
    from calibration_pilot_worker import csv_write, summarize_case

    # Identical validation scores and costs. The model ID breaks the tie.
    scenario = dict(scheme='separate', repeat=0, fraction=.25)
    control = dict(temperature=1., shifts=[0., 0.])
    score = dict(loss=.3, f1_macro=.6, f1_weighted=.6, brier=.1)
    objectives = ('loss', 'f1_macro')
    models = [('pyboost', 'd5-t200'), ('tabpfn8', 'frozen8'), ('pyboost', 'd3-t40')]
    rows = [dict(case='sample', family=family, model_id=model, **scenario,
                 cost_bytes=100 if family == 'pyboost' else None,
                 fitted_temperature=control, refit_temperature_rows=1, refit_shifts_rows=1,
                 validation={p.name: score for p in POLICIES},
                 choices={o: dict(policy='raw', validation=score, control=control) for o in objectives})
            for family, model in models]
    candidates = [dict(model_id=model, cost_bytes=100, policy='raw', validation=score)
                  for family, model in models if family == 'pyboost']
    choices = [dict(**scenario, objective=o, budget_ratio=b / 100, budget_bytes=b,
                    chosen=choose_model(candidates, o, b))
               for o in objectives for b in (50, 100)]
    case = dict(case='sample', rows=rows, budget_choices=choices, reference_b0_bytes=100,
                models=[dict(family=f, identity=m) for f, m in models])
    y = np.array([0, 1])
    raw = {key: np.array([[1., 0.], [0., 1.]]) for key in models}
    fixed, budgets = summarize_case(case, y, raw)

    def verify(path):
        csv_write(path / 'fixed_models.csv', fixed)
        csv_write(path / 'budget_choices.csv', budgets)
        return audit.audit_tables(path, [case], lambda name, f, m, c: audit.independent_quality(y, raw[f, m], c))

    return case, fixed, budgets, verify


def test_audit_worker_round_trip_infeasible_and_tie(audit, tmp_path, pilot):
    case, fixed, budgets, verify = pilot
    plan = dict(scheme='separate', repeat=0, fraction=.25, refit_temperature=[0], refit_shifts=[1])
    audit.check_case(case, [plan], [.5, 1.], 2)
    assert [b['status'] for b in budgets] == ['infeasible', 'evaluated'] * 2
    assert budgets[-1]['model_id'] == 'd3-t40'
    fixed.reverse()
    budgets.reverse()
    result = verify(tmp_path)
    assert (result['fixed_rows'], result['budget_rows'], result['scalar_metrics_checked']) == (2, 4, 24)
    assert result['max_metric_error'] < 2e-11


@pytest.mark.parametrize('damage', ['drop', 'duplicate', 'choice', 'cost', 'policy', 'foreign', 'no-model'])
def test_reject_damaged_seal_before_csv(audit, pilot, damage):
    case, _, _, _ = pilot
    plan = dict(scheme='separate', repeat=0, fraction=.25, refit_temperature=[0], refit_shifts=[1])
    if damage == 'drop':
        case['budget_choices'].pop()
    elif damage == 'duplicate':
        case['rows'][-1] = case['rows'][0]
    elif damage == 'choice':
        case['budget_choices'][-1]['chosen']['model_id'] = 'd5-t200'
    elif damage == 'cost':
        case['budget_choices'][-1]['chosen']['cost_bytes'] = 1
    elif damage == 'policy':
        case['rows'][0]['choices']['loss']['policy'] = 'temperature'
    elif damage == 'foreign':
        case['rows'][0]['repeat'] = 1
    else:
        case['budget_choices'][0]['chosen'] = case['budget_choices'][1]['chosen']
    with pytest.raises(ValueError):
        audit.check_case(case, [plan], [.5, 1.], 2)


@pytest.mark.parametrize('which', ['fixed', 'budget'])
@pytest.mark.parametrize('damage', ['drop', 'duplicate', 'extra', 'foreign'])
def test_exact_multisets_before_scoring(audit, tmp_path, pilot, which, damage, monkeypatch):
    _, fixed, budgets, verify = pilot
    rows = fixed if which == 'fixed' else budgets
    if damage == 'drop':
        rows.pop()
    elif damage == 'duplicate':
        rows[-1] = rows[0]
    elif damage == 'extra':
        rows.append(rows[0])
    else:
        rows[0]['case'] = 'another'
    monkeypatch.setattr(audit, 'independent_quality', lambda *args: pytest.fail('scored before key checks'))
    with pytest.raises(ValueError, match='keys'):
        verify(tmp_path)


def test_headers_only(audit, tmp_path, pilot):
    case, _, _, verify = pilot
    verify(tmp_path)
    for path in tmp_path.glob('*.csv'):
        path.write_text(path.read_text().splitlines()[0] + '\n')
    with pytest.raises(ValueError, match='keys'):
        audit.audit_tables(tmp_path, [case], None)


@pytest.mark.parametrize('table,index,key,value', [
    ('budget', 0, 'status', 'evaluated'), ('budget', 0, 'model_id', 'd3-t40'),
    ('budget', 0, 'test_loss', .3), ('budget', 1, 'status', 'infeasible'),
    ('budget', 1, 'status', 'unknown'), ('budget', 1, 'model_id', 'd5-t200'),
    ('budget', 1, 'policy', 'temperature'), ('budget', 1, 'cost_bytes', 99),
    ('budget', 1, 'budget_bytes', 101), ('budget', 1, 'budget_ratio', 2),
    ('budget', 1, 'test_f1', 'NaN'), ('budget', 1, 'validation_loss', .5),
    ('fixed', 0, 'temperature', 2), ('fixed', 0, 'loss_policy', 'temperature'),
    ('fixed', 0, 'loss_test_brier', .4), ('fixed', 0, 'raw_brier', .4),
    ('fixed', 1, 'delta_temperature_loss', 2e-11), ('fixed', 1, 'raw_loss', 'inf'),
])
def test_decision_fields_and_metrics_must_match(tmp_path, pilot, table, index, key, value):
    _, fixed, budgets, verify = pilot
    (fixed if table == 'fixed' else budgets)[index][key] = value
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_bad_input_removes_previous_success(audit, tmp_path, monkeypatch):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(dict(calibration_pilot_completed=dict(path=str(config), sha256='wrong'))))
    old = tmp_path / 'audit_report.json'
    old.write_text('{"status":"passed"}')
    monkeypatch.setattr(sys, 'argv', ['audit', str(config), str(tmp_path)])
    with pytest.raises(RuntimeError, match='immutable input'):
        audit.main()
    assert not old.exists()


def test_seal_status_checked_even_with_optimized_python(audit, tmp_path, monkeypatch):
    from budget_quality_worker import digest

    seal = tmp_path / 'pretest_choices.json'
    seal.write_text('{"status":"invalid"}')
    report = tmp_path / 'report.json'
    report.write_text(json.dumps(dict(pretest_seal_sha256=digest(seal))))
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(dict(calibration_pilot_completed=dict(path=str(report), sha256=digest(report)))))
    monkeypatch.setattr(sys, 'argv', ['audit', str(config), str(tmp_path)])
    with pytest.raises(ValueError, match='seal'):
        audit.main()


@pytest.mark.parametrize('damage', ['missing_pin', 'file', 'file_and_manifest', 'wrong_family', 'report', 'development', 'seal'])
def test_cached_predictions_require_independent_manifest_pin(tmp_path, damage):
    from calibration_pilot_worker import digest, test_predictions

    base = tmp_path / 'test' / 'sample' / 'tabpfn8'
    base.mkdir(parents=True)
    data, split = tmp_path / 'data.npz', tmp_path / 'split.npz'
    np.savez(data, features=[[1.]], target=[1])
    np.savez(split, test=[0])
    record = dict(case_id='sample', case=dict(split_file=str(split), split_sha256=digest(split)),
                  dataset=dict(path=str(data), sha256=digest(data)))
    seal = tmp_path / 'seal.json'
    seal.write_text(json.dumps(dict(status='calibration_choices_sealed_before_test', cases=[])))
    manifest, cache = base / 'test.json', base / 'prediction.npz'

    def save(raw, replace_manifest=True):
        np.savez(cache, indices=[0], target=[1], raw=raw)
        if replace_manifest:
            item = dict(path=str(cache), sha256=digest(cache))
            manifest.write_text(json.dumps(dict(predictions=dict(frozen8=item), pretest_seal_sha256='original')))

    save([[0., 1.]])
    pins = dict(tabpfn8=digest(manifest))
    report = tmp_path / 'report.json'
    report.write_text(json.dumps(dict(pretest_seal_sha256='original')))
    source = dict(report=str(report), report_sha256=digest(report), test_manifest_sha256=dict(sample=pins))
    args = (dict(budget_quality_source=source), record, [('tabpfn8', dict(identity='frozen8'), None)], seal)
    _, predictions, _ = test_predictions(*args, tmp_path / 'ok')
    np.testing.assert_array_equal(predictions['tabpfn8', 'frozen8'], [[0., 1.]])
    # A newly produced stage-1 report carries its own per-case, per-family bindings.
    from budget_quality_worker import record_manifest, summarize
    (tmp_path / 'pretest_choices.json').write_text(json.dumps(dict(choices=[])))
    (tmp_path / 'development_manifest.json').write_text(json.dumps(dict(records=[])))
    seal_hash = digest(tmp_path / 'pretest_choices.json')
    content = json.loads(manifest.read_bytes())
    content['pretest_seal_sha256'] = seal_hash
    manifest.write_text(json.dumps(content))
    collected = {}
    row = dict(case_id='sample', family='tabpfn8')
    with pytest.raises(RuntimeError, match='seal'):
        record_manifest(collected, base, row, 'unrelated')
    record_manifest(collected, base, row, seal_hash)
    summarize(dict(quality_cases=['sample'], depths=[], prefixes=[]), [row], tmp_path, collected)
    pins = collected['sample']
    source.pop('test_manifest_sha256')
    source['report_sha256'] = digest(report)
    development = dict(sha256=digest(tmp_path / 'development_manifest.json'))
    args[0]['calibration_pilot'] = dict(source_development=development)
    _, predictions, _ = test_predictions(*args, tmp_path / 'bound')
    np.testing.assert_array_equal(predictions['tabpfn8', 'frozen8'], [[0., 1.]])
    if damage in ('missing_pin', 'wrong_family', 'seal'):
        report.write_text(json.dumps(dict(pretest_seal_sha256='old' if damage == 'seal' else seal_hash)))
        source['report_sha256'] = digest(report)
        source['test_manifest_sha256'] = collected
    if damage == 'report':
        report.write_text('{}')
    elif damage == 'development':
        development['sha256'] = 'another'
    elif damage == 'missing_pin':
        source.pop('test_manifest_sha256')
    elif damage == 'wrong_family':
        pins['pyboost'] = pins.pop('tabpfn8')
    elif damage in ('file', 'file_and_manifest'):
        save([[1., 0.]], damage == 'file_and_manifest')
    with pytest.raises(RuntimeError, match='changed|manifest'):
        test_predictions(*args, tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()
