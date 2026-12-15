"""Independent H-CAL1 replay; run inside the recorded child source snapshot.

No output calibration or tree fitting occurs here. The auditor verifies saved
rankings, test metrics, row boundaries and exact resident-array accounting.
"""
import argparse
from collections import Counter
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from calibration_pilot_core import FIXED_MODELS, POLICIES
from budget_quality_worker import digest, write, locked, event, native_load


def policy_meta(name):
    temperature=name.startswith('temperature')
    fraction=float(name.split('_shift_')[1]) if '_shift_' in name else 0.
    return temperature,fraction


def policy_rank(name,score,objective):
    temp,fraction=policy_meta(name)
    tail=(int(temp)+int(fraction>0),fraction,name)
    return ((score['loss'],*tail) if objective=='loss' else
            (-score['f1_macro'],score['loss'],*tail))


def independent_quality(target,raw,control):
    z=raw.astype(np.float64)/control['temperature']
    exp=np.exp(z-z.max(axis=1,keepdims=True));p=exp/exp.sum(axis=1,keepdims=True)
    p=np.clip(p,1e-6,1-1e-6);p=p/p.sum(axis=1,keepdims=True)
    c=z.shape[1];pred=(z-control['shifts']).argmax(axis=1)
    truth=np.eye(c)[target]
    return dict(loss=float(-np.log(np.clip(p[np.arange(len(target)),target],1e-7,1-1e-7)).mean()),
        brier=float(np.square(p-truth).sum(axis=1).mean()),
        f1_macro=float(f1_score(target,pred,labels=np.arange(c),average='macro',zero_division=0)),
        f1_weighted=float(f1_score(target,pred,labels=np.arange(c),average='weighted',zero_division=0)))


OBJECTIVES = ('loss', 'f1_macro')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_keys(actual, expected, label):
    actual, expected = Counter(actual), Counter(expected)
    if not expected or actual != expected or any(n != 1 for n in expected.values()):
        raise ValueError(f'{label} keys: missing {list((expected-actual).items())[:3]}, '
                         f'extra {list((actual-expected).items())[:3]}')


def scenario(row):
    return row['scheme'], int(row['repeat']), float(row['fraction'])


def model_key(row):
    return row['case'], row['family'], row['model_id'], *scenario(row)


def budget_key(row):
    return *scenario(row), row['objective'], float(row['budget_ratio'])


def check_plans(plans, y, train, test, development_indices):
    n = len(y)
    outer = [*train, *test, *development_indices]
    require(len(outer) == len(set(outer)), 'duplicate or overlapping outer roles')
    grid = product(('separate', 'pooled', 'crossfit'), range(10), (.25, .5, 1.))
    check_keys(map(scenario, plans), grid, 'plans')
    for plan in plans:
        crossfit = plan['scheme'] == 'crossfit'
        require(len(plan['folds']) == (3 if crossfit else 1), 'incomplete folds')
        validations = []
        refit = plan['refit_temperature'], plan['refit_shifts']
        used = set(refit[0]) | set(refit[1])
        for fold in plan['folds']:
            t, s, v = (fold[k] for k in ('temperature', 'shifts', 'validation'))
            for group in (t, s, v, *refit):
                require(group and len(group) == len(set(group)) and min(group) >= 0 and max(group) < n,
                        'invalid plan indices')
            require(not set(v).intersection(t+s), 'validation leakage')
            if plan['scheme'] == 'separate':
                require(not set(t).intersection(s), 'overlapping separate roles')
            else:
                require(t == s, 'pooled fitting rows differ')
            if not crossfit:
                require(refit == (t, s), 'unexpected refit rows')
            validations.extend(v)
            used.update(t+s+v)
        require(len(validations) == len(set(validations)), 'overlapping validation folds')
        if crossfit:
            require(sorted(validations) == list(range(n)) and refit[0] == refit[1], 'crossfit coverage')
        require(plan['unique_labels_used'] == len(used), 'incorrect label count')
    for repeat in range(10):
        for scheme in ('separate', 'pooled', 'crossfit'):
            group = sorted((p for p in plans if p['repeat'] == repeat and p['scheme'] == scheme),
                           key=lambda p:p['fraction'])
            for a, b in zip(group, group[1:]):
                for fa, fb in zip(a['folds'], b['folds']):
                    require(set(fa['temperature']) <= set(fb['temperature']) and
                            set(fa['shifts']) <= set(fb['shifts']) and fa['validation'] == fb['validation'],
                            'non-nested plans')


def check_policies(row, classes):
    scores = row['validation']
    require(set(scores) == {p.name for p in POLICIES} and set(row['choices']) == set(OBJECTIVES),
            'incomplete policies or objectives')
    require(scores['raw']['f1_macro'] == scores['temperature']['f1_macro'], 'temperature changed F1')
    for policy, score in scores.items():
        require(all(np.isfinite(list(score.values()))), 'nonfinite validation score')
        if '_shift_' in policy:
            base = 'temperature' if policy.startswith('temperature') else 'raw'
            require(all(score[k] == scores[base][k] for k in ('loss', 'brier')), 'shift changed probability')
    for objective, choice in row['choices'].items():
        names = ('raw', 'temperature') if objective == 'loss' else scores
        best = min(names, key=lambda name: policy_rank(name, scores[name], objective))
        require(choice['policy'] == best and choice['validation'] == scores[best], 'wrong policy')
    controls = [row['fitted_temperature'], *(c['control'] for c in row['choices'].values())]
    if row.get('matched_refit'):
        matched = row['matched_refit']
        controls.extend([matched['fitted_temperature'], *matched['choices'].values()])
    for control in controls:
        temp, shifts = control['temperature'], np.asarray(control['shifts'])
        require(.1-1e-7 <= temp <= 10 and float(np.float32(temp)) == temp, 'invalid temperature')
        require(shifts.shape == (classes,) and np.isfinite(shifts).all() and
                np.array_equal(shifts, shifts.astype(np.float32)), 'invalid shifts')


def check_case(case, plans, ratios, classes):
    """Cover the complete model × plan grid before trusting any sealed choice."""
    name = case['case']
    models = [(m['family'], m['identity']) for m in case['models']]
    require(set(models).issuperset(FIXED_MODELS), 'missing fixed control')
    check_keys(map(model_key, case['rows']),
               ((name, *model, *scenario(p)) for model, p in product(models, plans)), 'development')
    check_keys(map(budget_key, case['budget_choices']),
               ((*scenario(p), o, b) for p, o, b in product(plans, OBJECTIVES, ratios)), 'sealed budgets')
    by_plan = {scenario(p): p for p in plans}
    pools = {key: [] for key in by_plan}
    for row in case['rows']:
        plan = by_plan[scenario(row)]
        require(all(row[f'refit_{key}_rows'] == len(plan[f'refit_{key}']) for key in ('temperature', 'shifts')),
                'refit size mismatch')
        matched = row['scheme'] == 'crossfit' and (row['family'], row['model_id']) in FIXED_MODELS
        require(bool(row.get('matched_refit')) == matched, 'matched refit coverage')
        check_policies(row, classes)
        if row['family'] == 'pyboost':
            pools[scenario(row)].append(row)
    for choice in case['budget_choices']:
        budget = int(np.floor(case['reference_b0_bytes'] * choice['budget_ratio']))
        require(choice['budget_bytes'] == budget, 'incorrect budget')
        pool = [r for r in pools[scenario(choice)] if r['cost_bytes'] <= budget]
        objective = choice['objective']

        def rank(r):
            score = r['choices'][objective]['validation']
            tail = score['loss'], r['cost_bytes'], r['model_id']
            return tail if objective == 'loss' else (-score['f1_macro'], *tail)

        expected = None
        if pool:
            selected = min(pool, key=rank)
            picked = selected['choices'][objective]
            expected = dict(model_id=selected['model_id'], cost_bytes=selected['cost_bytes'],
                            policy=picked['policy'], validation=picked['validation'])
        require(choice['chosen'] == expected, f'wrong budget choice: {name} {budget_key(choice)}')


def read_table(path, key, expected):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f'invalid header: {path.name}')
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows), f'ragged rows: {path.name}')
    check_keys(map(key, rows), expected, path.name)
    return rows


def check_fields(row, **expected):
    for field, value in expected.items():
        require(row[field] == ('' if value is None else str(value)), f'{row["case"]}: wrong {field}')


def audit_tables(root, cases, q):
    """Use only the checked seal for both key sets and all selection results."""
    index = {model_key(r): r for case in cases for r in case['rows']}
    fixed_keys = [k for k in index if k[1:3] in FIXED_MODELS]
    choices = {(case['case'], *budget_key(c)): c for case in cases for c in case['budget_choices']}
    fixed = read_table(root/'fixed_models.csv', model_key, fixed_keys)
    budgets = read_table(root/'budget_choices.csv', lambda r: (r['case'], *budget_key(r)), choices.keys())
    checked_metrics = 0
    max_error = 0.

    def compare(value, expected):
        nonlocal checked_metrics, max_error
        error = abs(float(value)-expected)
        require(error < 2e-11, f'metric mismatch: {value} vs {expected}')
        max_error = max(max_error, error)
        checked_metrics += 1

    for row in fixed:
        r = index[model_key(row)]
        model = row['case'], row['family'], row['model_id']
        check_fields(row, temperature=r['fitted_temperature']['temperature'],
                     temperature_fit_rows=r['refit_temperature_rows'], shift_fit_rows=r['refit_shifts_rows'])
        c = len(r['fitted_temperature']['shifts'])
        raw = q(*model, dict(temperature=1., shifts=[0.]*c))
        temp = q(*model, r['fitted_temperature'])
        compare(row['raw_loss'], raw['loss'])
        compare(row['raw_f1'], raw['f1_macro'])
        compare(row['temperature_loss'], temp['loss'])
        compare(row['temperature_brier'], temp['brier'])
        # Additional CSV consistency checks, outside the historical metric count.
        require(abs(float(row['raw_brier']) - raw['brier']) < 2e-11 and
                abs(float(row['delta_temperature_loss']) - (temp['loss'] - raw['loss'])) < 2e-11,
                'wrong raw Brier or delta loss')
        for objective in OBJECTIVES:
            picked = r['choices'][objective]
            check_fields(row, **{objective+'_'+key: value for key, value in dict(
                policy=picked['policy'], temperature=picked['control']['temperature'],
                validation_loss=picked['validation']['loss'], validation_f1=picked['validation']['f1_macro']).items()})
            score = q(*model, picked['control'])
            compare(row[objective+'_test_loss'], score['loss'])
            compare(row[objective+'_test_f1'], score['f1_macro'])
            compare(row[objective+'_test_brier'], score['brier'])
        matched = r.get('matched_refit')
        if matched:
            check_fields(row, matched_refit_rows=matched['rows'])
            compare(row['matched_temperature_loss'], q(*model, matched['fitted_temperature'])['loss'])
            compare(row['matched_selected_loss'], q(*model, matched['choices']['loss'])['loss'])
            compare(row['matched_selected_f1'], q(*model, matched['choices']['f1_macro'])['f1_macro'])
        else:
            check_fields(row, matched_refit_rows=None, matched_temperature_loss=None,
                         matched_selected_loss=None, matched_selected_f1=None)
    for row in budgets:
        choice = choices[(row['case'], *budget_key(row))]
        check_fields(row, budget_bytes=choice['budget_bytes'])
        chosen = choice['chosen']
        if chosen is None:
            check_fields(row, status='infeasible', model_id=None, policy=None, cost_bytes=None,
                         temperature=None, test_loss=None, test_f1=None, validation_loss=None, validation_f1=None)
            continue
        model = row['case'], 'pyboost', chosen['model_id']
        r = index[(*model, *scenario(choice))]
        control = r['choices'][choice['objective']]['control']
        check_fields(row, status='evaluated', model_id=chosen['model_id'], policy=chosen['policy'],
                     cost_bytes=chosen['cost_bytes'], temperature=control['temperature'],
                     validation_loss=chosen['validation']['loss'], validation_f1=chosen['validation']['f1_macro'])
        score = q(*model, control)
        compare(row['test_loss'], score['loss'])
        compare(row['test_f1'], score['f1_macro'])
    return dict(scalar_metrics_checked=checked_metrics, max_metric_error=max_error,
                fixed_rows=len(fixed), budget_rows=len(budgets))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    audit_path = args.output/'audit_report.json'
    audit_path.unlink(missing_ok=True)
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    src = cfg['calibration_pilot_completed']
    report = locked(src['path'], src['sha256'])
    root = Path(src['path']).parent
    seal = locked(root/'pretest_choices.json', report['pretest_seal_sha256'])
    require(seal['status'] == 'calibration_choices_sealed_before_test', 'invalid seal')
    require(report['status'] == 'complete_paused_for_discussion' and report['config'] == cfg['calibration_pilot']
            and report['cases'] == seal['cases'], 'inconsistent source report')
    require(report['new_tree_fits'] == report['new_boosting_rounds'] == seal['new_tree_fits'] == 0 and
            report['test_used_for_selection'] is seal['test_used_for_selection'] is False
            and report['gpu_execution'] is False, 'invalid pilot execution')
    check_keys((item['case'] for item in seal['cases']), cfg['quality_cases'], 'cases')
    source = cfg['calibration_pilot']['source_development']
    original = locked(source['path'], source['sha256'])
    expected_locks = {source['path']: source['sha256']}
    for path, sha in seal['input_locks'].items():
        require(digest(path) == sha, f'input hash mismatch: {path}')

    cases, exported = [], []
    checked_policies = checked_budgets = checked_arrays = 0
    targets, test_indices, test_predictions, metrics = {}, {}, {}, {}
    for item in seal['cases']:
        case = locked(item['path'], item['sha256'])
        name = case['case']
        planfile = locked(case['plan_path'], case['plan_sha256'])
        require(name == item['case'] == planfile['case'] and len(case['rows']) == item['scenarios']
                and len(case['budget_choices']) == item['choices'], 'case seal mismatch')
        records = [r for r in original['records'] if r['case_id'] == name]
        native = next(r for r in records if r['family'] == 'pyboost')
        split, dataset = native['case'], native['dataset']
        expected_locks[split['split_file']] = split['split_sha256']
        expected_locks[dataset['path']] = dataset['sha256']
        with np.load(split['split_file'], allow_pickle=False) as f:
            train, test = f['train'], f['test']
            roles = [f[k] for k in ('calibration', 'control', 'selection')]
        dev = np.concatenate(roles)
        require(np.array_equal(dev, planfile['development_indices']) and
                list(map(len, roles)) == planfile['original_sizes'], 'development role mismatch')
        with np.load(dataset['path'], allow_pickle=False) as f:
            target = f['target']
        require(np.array_equal(np.sort(np.concatenate([train, dev, test])), np.arange(len(target))),
                'invalid outer split')
        y = target[dev]
        test_indices[name], targets[name] = test, target[test]
        plans = planfile['plans']
        check_plans(plans, y, train, test, dev)
        b0 = next(m['ledger']['deployed_array_bytes'] for m in native['models']
                  if m['identity'] == 'archival-d5-t200')
        require(case['reference_b0_bytes'] == b0, 'incorrect reference budget')
        models = {(r['family'], m['identity']): m for r in records if r['family'] in ('pyboost', 'tabpfn8')
                  for m in r['models'] if m['origin'] != 'archival_control' and
                  (r['family'] != 'pyboost' or (m['depth'] in (3, 5) and m['rounds'] in cfg['prefixes']))}
        check_keys(((m['family'], m['identity']) for m in case['models']), models.keys(), 'frozen models')
        inputs = dict(target=y, indices=dev)
        for model in case['models']:
            key = model['family'], model['identity']
            require(all(model[k] == models[key][k] for k in
                        ('artifact', 'sha256', 'development_file', 'development_sha256')), 'model source mismatch')
            expected_locks[model['artifact']] = model['sha256']
            expected_locks[model['development_file']] = model['development_sha256']
            require(all(seal['input_locks'][model[k]] == model[h] for k, h in
                        [('artifact', 'sha256'), ('development_file', 'development_sha256')]), 'unlocked model')
            with np.load(model['development_file'], allow_pickle=False) as f:
                logits = np.concatenate([f[r] for r in ('calibration', 'control', 'selection')])
            require(logits.shape == (len(y), split['outputs']), 'invalid development shape')
            inputs['__'.join(key)] = logits
            if model['family'] == 'pyboost':
                saved = native_load(model['artifact']).prepare_inference()
                nbytes = sum(getattr(saved.base, k).nbytes for k in
                             ('nodes', 'node_offsets', 'leaf_offsets', 'coefficients', 'basis', 'bias'))
                nbytes += sum(getattr(saved, k).nbytes for k in ('indptr', 'columns', 'values', 'decision_shifts'))
                rows = [r for r in case['rows'] if (r['family'], r['model_id']) == key]
                require(nbytes == saved.resident_bytes and all(r['cost_bytes'] == nbytes+4 for r in rows),
                        f'wrong resident bytes: {name} {key}')
                checked_arrays += 1
        check_case(case, plans, cfg['budget_ratios'], split['outputs'])
        checked_policies += len(case['rows'])*len(OBJECTIVES)
        checked_budgets += len(case['budget_choices'])
        cases.append(case)
        inp = args.output/'inputs'/(name+'.npz')
        inp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(inp, **inputs)
        exported.append(dict(case=name, path=str(inp), sha256=digest(inp), models=len(case['models'])))
    require(expected_locks == seal['input_locks'], 'incomplete input locks')
    for pred in report['prediction_audit']:
        require(digest(pred['path']) == pred['sha256'], f"prediction hash mismatch: {pred['path']}")
        case = Path(pred['path']).parent.name
        key = case, pred['family'], pred['model']
        require(key not in test_predictions, f'duplicate prediction: {key}')
        with np.load(pred['path'], allow_pickle=False) as f:
            require(np.array_equal(test_indices[case], f['indices']) and np.array_equal(targets[case], f['target']),
                    f'prediction row mismatch: {key}')
            test_predictions[key] = f['raw']
    check_keys(test_predictions.keys(), ((c['case'], m['family'], m['identity'])
                                         for c in cases for m in c['models']), 'predictions')

    def q(case, family, model, control):
        key = case, family, model, control['temperature'], tuple(control['shifts'])
        if key not in metrics:
            metrics[key] = independent_quality(targets[case], test_predictions[(case, family, model)], control)
        return metrics[key]

    results = audit_tables(root, cases, q)
    for path, sha in seal['input_locks'].items():
        require(digest(path) == sha, f'input changed during audit: {path}')
    write(audit_path, dict(status='passed', source_report_sha256=src['sha256'],
          pretest_seal_sha256=report['pretest_seal_sha256'], policy_choices_checked=checked_policies,
          budget_choices_checked=checked_budgets, pyboost_array_ledgers_checked=checked_arrays,
          input_exports=exported, **results, new_tree_fits=0, new_output_fits=0,
          test_used_for_selection=False, gpu_execution=False))
    event('calibration_independent_audit_passed', policy_choices=checked_policies, budget_choices=checked_budgets,
          exact_array_ledgers=checked_arrays, scalar_metrics=results['scalar_metrics_checked'],
          max_metric_error=results['max_metric_error'], fixed_rows=results['fixed_rows'],
          budget_rows=results['budget_rows'], new_tree_fits=0, new_output_fits=0)


if __name__ == '__main__':
    main()
