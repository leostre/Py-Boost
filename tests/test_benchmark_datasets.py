"""Dataset registry, target normalization and split contracts."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from sklearn.model_selection import train_test_split

from experiments.benchmark_datasets import (
    DATASETS,
    LoadedDataset,
    Task,
    _binary_targets,
    _labels_to_indicator,
    _load_age_prediction,
    _prepare_moa,
    _prepare_rt_iot,
    _subsample_indices,
    rt_iot_split_metadata,
    split_benchmark_dataset,
    split_benchmark_indices,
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
    assert DATASETS["moa"].expected_features == 875
    assert DATASETS["moa"].expected_outputs == 206
    assert DATASETS["dionis"].data_id == 41167
    assert DATASETS["dionis"].expected_outputs == 355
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


def test_moa_preparation_matches_sketchboost_encoding_and_target_order():
    features_frame = pd.DataFrame({
        "sig_id": ["b", "a"],
        "cp_type": ["trt_cp", "ctl_vehicle"],
        "cp_time": [24, 72],
        "cp_dose": ["D2", "D1"],
        "g-0": [1.5, -2.0],
    })
    target_frame = pd.DataFrame({
        "sig_id": ["a", "b"],
        "target_0": [1, 0],
        "target_1": [0, 1],
    })

    features, target = _prepare_moa(features_frame, target_frame)

    assert features.dtype == np.float32
    assert target.dtype == np.float32
    np.testing.assert_array_equal(
        features,
        np.array([[0, 24, 0, 1.5], [1, 72, 1, -2.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        target,
        np.array([[0, 1], [1, 0]], dtype=np.float32),
    )


def test_moa_preparation_rejects_unmatched_targets():
    features_frame = pd.DataFrame({
        "sig_id": ["a", "b"],
        "cp_type": ["trt_cp", "trt_cp"],
        "cp_time": [24, 48],
        "cp_dose": ["D1", "D2"],
    })
    target_frame = pd.DataFrame({"sig_id": ["a", "c"], "target_0": [1, 0]})

    with pytest.raises(ValueError, match="align"):
        _prepare_moa(features_frame, target_frame)


def _rt_rows():
    # Each vector occurs with two labels and both signs of zero.
    X = np.repeat(np.column_stack((np.zeros(10), np.arange(10))), 4, axis=0).astype(np.float32)
    X[1::2, 0] = -0.0
    y = np.tile([0, 1, 0, 1], 10)
    return LoadedDataset(DATASETS["rt_iot2022"], X, y, np.arange(101, 141))


def test_historical_rows_reproduce_original_order_and_report_overlap():
    data = _rt_rows()
    expected = train_test_split(np.arange(40), stratify=data.target, random_state=242, test_size=0.2)
    train, test = split_benchmark_indices(data, 242, split_mode="historical_rows")
    np.testing.assert_array_equal(train, expected[0])
    np.testing.assert_array_equal(test, expected[1])
    assert all(np.array_equal(a, b) for a, b in zip(split_benchmark_indices(data, 242), expected))
    groups, metadata = rt_iot_split_metadata(
        data, train, test, split_mode="historical_rows", test_size=0.2
    )
    train_rows = set(map(tuple, data.features[train]))
    test_rows = list(map(tuple, data.features[test]))
    assert metadata["seen_test_rows"] == sum(row in train_rows for row in test_rows) > 0
    assert metadata["shared_groups"] == len(train_rows.intersection(test_rows))
    assert len(set(groups)) == 10
    with pytest.raises(ValueError, match="shared groups"):
        rt_iot_split_metadata(data, train, test, split_mode="feature_groups", test_size=0.2)
    with pytest.raises(ValueError, match="partition"):
        rt_iot_split_metadata(data, train[:-1], test, split_mode="historical_rows", test_size=0.2)


@settings(max_examples=20, deadline=None)
@given(order=st.permutations(range(40)), seed=st.integers(0, 1000))
def test_feature_groups_conserve_rows_and_ids_through_permutation(order, seed):
    data = _rt_rows()
    shuffled = replace(data, features=data.features[order], target=data.target[order],
                       sample_indices=data.sample_indices[order])
    results = []
    for sample in (data, shuffled):
        train, test = split_benchmark_indices(sample, seed, split_mode="feature_groups")
        assert sorted([*train, *test]) == list(range(40))
        assert set(map(tuple, sample.features[train])).isdisjoint(map(tuple, sample.features[test]))
        arrays = split_benchmark_dataset(sample, seed, split_mode="feature_groups")
        for actual, expected in zip(arrays, (sample.features[train], sample.features[test],
                                             sample.target[train], sample.target[test])):
            np.testing.assert_array_equal(actual, expected)
        groups, meta = rt_iot_split_metadata(
            sample, train, test, split_mode="feature_groups", test_size=0.2
        )
        assert meta["actual_test_fraction"] == meta["requested_test_fraction"] == 0.2
        assert meta["seen_test_rows"] == meta["shared_groups"] == 0
        assert meta["n_groups"] == 10 and not meta["limitations"]
        assert meta["train_class_counts"] == [16, 16] and meta["test_class_counts"] == [4, 4]
        assert len(meta["groups_sha256"]) == len(meta["split_sha256"]) == 64
        results.append((sample.sample_indices[train].tolist(), sample.sample_indices[test].tolist(),
                        groups[np.argsort(sample.sample_indices)].tolist(), json.dumps(meta, sort_keys=True)))
    assert results[0] == results[1]


def test_grouped_validation_is_confined_to_outer_training_groups():
    data = _rt_rows()
    outer, test = split_benchmark_indices(data, 242, split_mode="feature_groups")
    train, valid = split_benchmark_indices(data, 12, 0.25, split_mode="feature_groups", subset_indices=outer)
    assert sorted([*train, *valid]) == sorted(outer)
    assert (len(train), len(valid), len(test)) == (24, 8, 8)
    groups, meta = rt_iot_split_metadata(
        data, train, valid, split_mode="feature_groups", test_size=0.25, subset_indices=outer
    )
    assert meta["n_groups"] == 8
    assert sum(len(set(groups[part])) for part in (train, valid, test)) == 10
    with pytest.raises(ValueError, match="partial group"):
        split_benchmark_indices(data, 12, split_mode="feature_groups", subset_indices=outer[:-1])


def test_group_identity_uses_all_features_and_split_identity_uses_ordered_source_ids():
    data = _rt_rows()
    data.features[0, 0] = 1
    data.features[4:8, 0] = np.nan
    original = data.features.copy()
    train, test = split_benchmark_indices(data, 242, split_mode="feature_groups")
    kwargs = dict(split_mode="feature_groups", test_size=0.2)
    groups, meta = rt_iot_split_metadata(data, train, test, **kwargs)
    assert groups[0] != groups[1] == groups[2] == groups[3]
    assert len(set(groups[4:8])) == 1
    assert meta["n_groups"] == 11
    np.testing.assert_array_equal(data.features, original)
    assert np.signbit(data.features[1, 0])
    _, reordered = rt_iot_split_metadata(data, train[::-1], test, **kwargs)
    assert meta["groups_sha256"] == reordered["groups_sha256"]
    assert meta["split_sha256"] != reordered["split_sha256"]
    changed = replace(data, features=original.copy())
    changed.features[0, 0] = 2
    _, altered = rt_iot_split_metadata(changed, train, test, **kwargs)
    assert meta["groups_sha256"] != altered["groups_sha256"]
    assert meta["split_sha256"] == altered["split_sha256"]


def test_indivisible_groups_report_fraction_and_missing_test_class():
    data = LoadedDataset(DATASETS["rt_iot2022"], np.repeat([[1], [2], [3]], [4, 3, 5], axis=0),
                         np.repeat([0, 0, 1], [4, 3, 5]))
    train, test = split_benchmark_indices(data, 242, split_mode="feature_groups")
    _, meta = rt_iot_split_metadata(
        data, train, test, split_mode="feature_groups", test_size=0.2
    )
    assert meta["actual_test_fraction"] == 0.25
    assert meta["train_class_counts"] == [4, 5]
    assert meta["test_class_counts"] == [3, 0]
    assert len(meta["limitations"]) >= 2
    with pytest.raises(ValueError, match="training"):
        split_benchmark_indices(replace(data, target=data.features[:, 0]), 242, split_mode="feature_groups")


def test_grouped_mode_rejects_ambiguous_ids_unknown_modes_and_other_datasets():
    data = _rt_rows()
    with pytest.raises(ValueError, match="sample_indices"):
        split_benchmark_indices(replace(data, sample_indices=np.zeros(40, dtype=int)),
                                242, split_mode="feature_groups")
    with pytest.raises(ValueError, match="rt_iot2022"):
        split_benchmark_indices(replace(data, spec=DATASETS["helena"]), 242, split_mode="feature_groups")
    with pytest.raises(ValueError, match="split_mode"):
        split_benchmark_indices(data, 242, split_mode="unsupported")


def test_large_duplicate_group_does_not_displace_a_feasible_balanced_holdout():
    # A 21-row vector would consume the entire test budget by itself.
    features = np.r_[np.zeros(21, dtype=int), np.arange(1, 80)]
    data = LoadedDataset(DATASETS["rt_iot2022"], features[:, None], np.repeat([0, 1], [70, 30]))
    train, test = split_benchmark_indices(data, 242, split_mode="feature_groups")
    np.testing.assert_array_equal(np.bincount(data.target[test]), [14, 6])
    assert not set(features[train]) & set(features[test])


@pytest.mark.parametrize("parts, expected", [
    (("1,2", "0,1"), [[1, 2], [0, 1]]),
    (("1,2", "1,101"), [[0, 1], [0, 100]]),
    (("1,101", "1,2"), [[0, 100], [0, 1]]),
    (("1,2", "1,3"), [[1, 2], [1, 3]]),
])
def test_mediamill_uses_one_label_origin_across_files(tmp_path, parts, expected):
    import bz2
    from experiments import benchmark_datasets as datasets

    folder = tmp_path / "mediamill"
    folder.mkdir()
    for file, labels in zip(datasets.MEDIAMILL_FILES, parts):
        (folder / file).write_bytes(bz2.compress(f"{labels} 1:0.5\n".encode()))
    features, targets = datasets._load_mediamill(tmp_path)
    assert features.shape[0] == targets.shape[0] == 2
    assert [row.indices.tolist() for row in targets] == expected
