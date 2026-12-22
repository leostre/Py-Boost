"""Check launch batching and exact sums for the atomic histogram path."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from py_boost.gpu import utils


CASES = [
    # width, selected columns, nodes, bins, outputs, expected output batches
    (7, [0, 2, 6], 3, 32, 9, [9]),
    (12, [0, 9], 512, 256, 5, [2, 2, 1]),
    (5, [0, 1, 2], 1024, 256, 3, [1, 1, 1]),
    (12, [0, 4, 9], 1024, 256, 3, [1, 1, 1, 2, 1]),
    (27, list(range(27)), 16, 256, 200, [8] * 25 + [11] * 18 + [2]),
    (132, list(range(132)), 16, 256, 9, [1] * 9 + [9]),
]


def _problem(width, columns, nnodes, nbins, nout):
    rng = np.random.default_rng(42)
    encoded = rng.integers(0, nbins, size=(31, width), dtype=np.uint8)
    target = rng.integers(-4, 5, size=(31, nout)).astype(np.float32)
    nodes = rng.integers(0, nnodes, size=31, dtype=np.int32)
    rows = np.arange(0, 31, 2, dtype=np.uint64)
    cols = np.asarray(columns, dtype=np.uint64)
    outputs = np.arange(nout, dtype=np.uint64)[::-1].copy()
    return encoded, target, nodes, cols, rows, outputs


@pytest.mark.parametrize('width,columns,nnodes,nbins,nout,expected_batches', CASES)
def test_histogram_launch_batches(monkeypatch, width, columns, nnodes, nbins, nout, expected_batches):
    encoded, target, nodes, cols, rows, outputs = _problem(width, columns, nnodes, nbins, nout)
    padded = np.zeros((encoded.shape[0], ((width + 3) // 4) * 4), dtype=np.uint8)
    padded[:, :width] = encoded
    launches = []

    def group(columns, selected, groups, positions):
        selected[columns] = True
        groups[columns // 4] = True
        positions[columns] = np.arange(columns.size)

    def launch(row, packed, output, output_position, *args):
        launches.append((packed.ravel().tolist(), output.ravel().tolist(), output_position.ravel().tolist()))

    monkeypatch.setattr(utils, 'cp', np)
    monkeypatch.setattr(np, 'asnumpy', np.asarray, raising=False)
    monkeypatch.setattr(utils, 'feature_grouper_kernel', group)
    monkeypatch.setattr(utils, 'histogram_kernel_idx', launch)
    res = SimpleNamespace(shape=(nout, nnodes, len(columns), nbins))
    utils.fill_histogram(res, padded[:, :width], target, nodes, cols, rows, outputs)

    assert [len(output) for _, output, _ in launches] == expected_batches
    visited = [(group, pos, output) for groups, outputs_, positions in launches
               for group in groups for pos, output in zip(positions, outputs_)]
    assert sorted(visited) == sorted((int(group), pos, int(output))
                                    for group in np.unique(cols // 4)
                                    for pos, output in enumerate(outputs))


@pytest.mark.skipif(os.environ.get('HASBOOST_GPU_ACCEPTANCE') != '1', reason='GPU acceptance only')
@pytest.mark.parametrize('width,columns,nnodes,nbins,nout,expected_batches', CASES)
def test_atomic_histogram_matches_reference_on_gpu(width, columns, nnodes, nbins, nout, expected_batches):
    import cupy as cp

    encoded, target, nodes, cols, rows, outputs = _problem(width, columns, nnodes, nbins, nout)
    expected = np.zeros((nout, nnodes, len(columns), nbins), dtype=np.float32)
    for pos, output in enumerate(outputs):
        for colpos, col in enumerate(cols):
            np.add.at(expected[pos, :, colpos, :], (nodes[rows], encoded[rows, col]), target[rows, output])
    actual = cp.zeros(expected.shape, dtype=cp.float32)
    utils.fill_histogram(actual, utils.pad_and_move(encoded), cp.asarray(target), cp.asarray(nodes),
                         cp.asarray(cols), cp.asarray(rows), cp.asarray(outputs))
    np.testing.assert_array_equal(actual.get(), expected)
