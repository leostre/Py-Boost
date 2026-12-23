"""Compute all-feature reference trajectories for the Helena/Otto sampler study.

python -m experiments.feature_sampling_reference SERIES_DIR OUTPUT_DIR
Each fold-0 fit uses its own early stopping. The per-round archives retain
node-by-feature gains, masks, and lossless replay inputs for the gradients:
start at base_logits, use the multiclass training loss, then add leaf_values
indexed by row_leaf for the next round. grad_crc32 checks the replayed bytes.
This diagnostic is intentionally outside the timing benchmark.
"""
import argparse
from copy import copy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
from unittest.mock import patch
from zipfile import ZipFile
from zlib import crc32

import cupy as cp
import numpy as np
from scipy.stats import t

from experiments.feature_sampling_benchmark import (
    CASES, ROOT, Run, fit_and_measure, fold_zero, load_data, settings,
)
from experiments.reproducibility import array_fingerprint, source_fingerprint
from py_boost.callbacks.callback import Callback
from py_boost.gpu import utils
from py_boost.sampling.features import FEATURE_SCORES


def member(archive, name, **arrays):
    buf = BytesIO()
    np.savez(buf, **arrays)
    archive.writestr(name, buf.getvalue())


def node_metrics(gains, masks):
    best = gains.max(axis=1)
    positive = best > 0
    loss = hits = 0.
    for mask in masks:
        available = gains[:, mask].max(axis=1)
        loss += (best - available).sum(dtype=np.float64)
        hits += (positive & (best == available)).sum()
    return np.array([loss, hits]) / len(masks)


class Reference(Callback):
    def __init__(self, archive, seed):
        self.archive = archive
        self.seed = seed
        self.totals = {name: np.zeros(2) for name in CASES}
        self.nodes = self.positive = self.rounds = 0

    def before_train(self, info):
        self.ranker = copy(info['builder'])
        data = info['data']['train']
        self.ranker.feature_budget = data['features_gpu'].shape[1] // 2
        member(self.archive, 'train.npz', features=data['features_gpu'].get(),
               labels=data['target'].get(), base_logits=data['ensemble'][0].get(),
               outputs=np.arange(data['ensemble'].shape[1]))

    def before_iteration(self, info):
        self.rounds = info['num_iter'] + 1
        data = info['data']['train']
        x, g = data['features_gpu'], data['grad']
        self.grad_crc = crc32(g.get().tobytes(order='C'))
        rows = info['builder'].subsampler()
        self.rows = rows.get().astype(np.int32)
        self.masks = {}
        for case, (mode, scope) in CASES.items():
            if mode == 'uniform':
                self.masks[case] = np.stack([
                    np.random.default_rng([self.seed, self.rounds, draw]).choice(
                        x.shape[1], self.ranker.feature_budget, replace=False)
                    for draw in range(1, 33)])
            else:
                self.ranker.feature_score = FEATURE_SCORES[mode]
                selected = self.ranker._rank_features(x, g, rows if scope == 'on_selection' else None)
                self.masks[case] = selected.get()[None, :]
        self.levels = []
        self.node_ids = []

    def best_split(self, loss, columns):
        # The reference visits every input column in source order.
        result = self.original_best(loss, columns)
        if not np.array_equal(columns.get(), np.arange(loss.shape[1])):
            raise ValueError('Reference is not using all features in source order')
        gains = np.maximum(loss.max(axis=(2, 3)).get(), 0)
        if not np.isfinite(gains).all() or not np.array_equal(gains.max(axis=1), np.maximum(result[1].get(), 0)):
            raise ValueError('Per-feature gains disagree with the builder')
        self.levels.append(gains)
        return result

    def splitters(self, ids, *args, **kwargs):
        self.node_ids.append(np.asarray(ids).copy())
        return self.original_splitters(ids, *args, **kwargs)

    def after_iteration(self, info):
        gains = np.concatenate(self.levels)
        ids = np.concatenate(self.node_ids)
        if len(np.unique(ids)) != len(gains) or len(ids) != len(gains):
            raise ValueError('Node identifiers do not match gain rows')
        self.nodes += len(gains)
        self.positive += (gains.max(axis=1) > 0).sum()
        for case, masks in self.masks.items():
            self.totals[case] += node_metrics(gains, masks)
        last = info['data']['train']['last_tree']
        _, first, inverse = np.unique(last['leaves'].get().ravel(), return_index=True, return_inverse=True)
        values = last['preds'][cp.asarray(first)].get()
        leaf = inverse.astype(np.min_scalar_type(len(first)-1))
        member(self.archive, f'round-{self.rounds:05d}.npz', gains=gains, node_ids=ids,
               rows=self.rows, row_leaf=leaf, leaf_values=values, grad_crc32=self.grad_crc,
               **{case: mask.astype(np.uint8) for case, mask in self.masks.items()})
        return False

    def fit(self, params, x, y, indices):
        self.original_best = utils.get_best_split
        self.original_splitters = utils.get_cpu_splitters
        with patch.object(utils, 'get_best_split', self.best_split), patch.object(utils, 'get_cpu_splitters', self.splitters):
            return fit_and_measure(dict(params, callbacks=[self]), x, y, indices, False)


def verify_replay(path, rounds):
    from py_boost.gpu.losses.losses import CrossEntropyLoss
    loss = CrossEntropyLoss()
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read('train.npz'))) as data:
            y = cp.asarray(data['labels'])
            logits = cp.tile(cp.asarray(data['base_logits']), (len(y), 1))
        for i in range(1, rounds + 1):
            with np.load(BytesIO(archive.read(f'round-{i:05d}.npz'))) as data:
                grad, _ = loss.get_grad_hess(y, logits)
                if crc32(grad.get().tobytes(order='C')) != data['grad_crc32'].item():
                    raise ValueError(f'Gradient replay mismatch at round {i}')
                logits += cp.asarray(data['leaf_values'])[cp.asarray(data['row_leaf'])]


def run_one(series, directory, dataset, seed):
    baseline = json.loads((series / f'{dataset}-{seed}-uniform-plain.json').read_text())
    x, y = load_data(dataset)
    indices = fold_zero(len(x))
    if (array_fingerprint(x, y), array_fingerprint(*indices)) != (baseline['dataset_fingerprint'], baseline['split_fingerprint']):
        raise ValueError('Data or fold differs from the measured series')
    params = dict(settings(Run(dataset, seed, 'uniform', False)), colsample=1.)
    stem = f'{dataset}-{seed}'
    path = directory / (stem + '.zip')
    temporary = path.with_suffix('.partial')
    with ZipFile(temporary, 'w', allowZip64=True) as archive:
        recorder = Reference(archive, seed)
        result = recorder.fit(params, x, y, indices)
    if recorder.rounds != result['rounds_executed']:
        raise ValueError('Incomplete reference trajectory')
    overlap = min(recorder.rounds, len(baseline['row_checksums']))
    if result['row_checksums'][:overlap] != baseline['row_checksums'][:overlap]:
        raise ValueError('Structure rows differ from uniform timing control')
    verify_replay(temporary, recorder.rounds)
    temporary.replace(path)
    result.update(dataset=dataset, seed=seed, parameters=params, nodes=recorder.nodes,
                  positive_nodes=int(recorder.positive), checked_gradient_rounds=recorder.rounds,
                  paired_row_rounds=overlap, source_fingerprint=source_fingerprint(ROOT),
                  histogram_source_sha256=sha256(Path(utils.__file__).read_bytes()).hexdigest(),
                  split_fingerprint=baseline['split_fingerprint'], dataset_fingerprint=baseline['dataset_fingerprint'],
                  metrics={case: dict(mean_loss=total[0]/recorder.nodes,
                                      hit_fraction=total[1]/recorder.positive)
                           for case, total in recorder.totals.items()})
    tmp = directory / (stem + '.json.tmp')
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(directory / (stem + '.json'))
    print(stem, recorder.rounds, recorder.nodes, result['metrics'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('series', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for dataset in ('otto', 'helena'):
        differences = []
        for seed in (42, 43, 44):
            receipt = args.output / f'{dataset}-{seed}.json'
            if not receipt.exists():
                run_one(args.series, args.output, dataset, seed)
            result = json.loads(receipt.read_text())
            m = result['metrics']
            differences.append(m['topk_correlation_on_selection']['mean_loss'] - m['uniform']['mean_loss'])
        delta = np.mean(differences)
        margin = t.ppf(.975, 2)*np.std(differences, ddof=1)/np.sqrt(3)
        summary[dataset] = dict(deltas=differences, mean=delta, ci95=[delta-margin, delta+margin])
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
