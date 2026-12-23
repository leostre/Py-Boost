"""Pure dataset-registry and target-normalization tests."""

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark_datasets import (
    DATASETS,
    Task,
    _binary_targets,
    _labels_to_indicator,
    _load_age_prediction,
    _load_otto,
    _prepare_rt_iot,
    _subsample_indices,
)


def test_dataset_registry_has_expected_tasks_and_output_dimensions():
    assert DATASETS["helena"].task is Task.MULTICLASS
    assert DATASETS["helena"].expected_outputs == 100
    assert DATASETS["birds"].expected_outputs == 19
    assert DATASETS["yeast"].expected_outputs == 14
    assert DATASETS["genbase"].expected_features == 1185
    assert DATASETS["mnist"].expected_outputs == 10
    assert DATASETS["age_prediction"].expected_features == 64
    assert DATASETS["mediamill"].expected_outputs == 101
    assert DATASETS["rt_iot2022"].expected_features == 81
    assert DATASETS["rt_iot2022"].expected_outputs == 12


def test_binary_target_normalization_accepts_strings_and_preserves_shape():
    target = np.array([["no", "yes"], ["yes", "no"], ["no", "no"]])

    normalized = _binary_targets(target)

    assert normalized.shape == target.shape
    assert normalized.dtype == np.float32
    assert set(np.unique(normalized)) == {0.0, 1.0}


def test_binary_target_normalization_rejects_non_binary_columns():
    target = np.array([["a"], ["b"], ["c"]])

    with pytest.raises(ValueError, match="instead of 2"):
        _binary_targets(target)


def test_libsvm_labels_support_zero_and_one_based_indices():
    zero_based = _labels_to_indicator([(0.0, 2.0), (1.0,)], n_outputs=3)
    one_based = _labels_to_indicator([(1.0, 3.0), (2.0,)], n_outputs=3)

    expected = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32)
    np.testing.assert_array_equal(zero_based.toarray(), expected)
    np.testing.assert_array_equal(one_based.toarray(), expected)


def test_multiclass_subsample_indices_preserve_source_identity():
    target = np.repeat(np.arange(4), 25)

    selected = _subsample_indices(target, Task.MULTICLASS, 20, seed=42)

    assert selected.shape == (20,)
    assert len(np.unique(selected)) == 20
    assert set(np.unique(target[selected])) == {0, 1, 2, 3}


def test_otto_loader_excludes_id_and_encodes_target(tmp_path):
    source = tmp_path / "train.csv"
    source.write_text("id,feat_1,feat_2,target\n101,0,3,Class_2\n102,1,2,Class_1\n")

    features, target = _load_otto(source)

    np.testing.assert_array_equal(features, np.array([[0, 3], [1, 2]], dtype=np.float32))
    np.testing.assert_array_equal(target, np.array([1, 0], dtype=np.int32))


def test_age_prediction_loader_uses_union_of_fold_zero(tmp_path):
    cache_dir = tmp_path / "repo" / "data" / "benchmarks"
    source_dir = tmp_path / "repo" / "experiments" / "data" / "age_pred" / "fold_0"
    source_dir.mkdir(parents=True)
    columns = {f"emb_{index:04d}": [index, index + 1] for index in range(64)}
    train = pd.DataFrame({"client_id": [1, 2], "bins": [0, 1], **columns})
    test = pd.DataFrame({"client_id": [3, 4], "bins": [2, 3], **columns})
    train.to_csv(source_dir / "emb_train.csv", index=False)
    test.to_csv(source_dir / "emb_test.csv", index=False)

    features, target = _load_age_prediction(cache_dir)

    assert features.shape == (4, 64)
    assert target.tolist() == [0, 1, 2, 3]
    assert (cache_dir / "age_prediction" / "coles64_fold0_union.npz").exists()


def test_rt_iot_preparation_removes_endpoint_ports_and_encodes_categories():
    frame = pd.DataFrame({
        "id.orig_p": [1, 2, 3],
        "id.resp_p": [4, 5, 6],
        "proto": ["tcp", "udp", "tcp"],
        "value": [0.5, 1.5, 2.5],
    })

    features, target = _prepare_rt_iot(frame, ["normal", "attack", "normal"])

    assert features.shape == (3, 2)
    assert features.dtype == np.float32
    assert target.dtype == np.int32
    assert target.tolist() == [1, 0, 1]
