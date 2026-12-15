"""Dataset registry and effectful loaders for HASBoost benchmarks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import sparse
from sklearn.datasets import fetch_openml
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from experiments.reproducibility import array_fingerprint


class Task(str, Enum):
    MULTICLASS = "multiclass"
    MULTILABEL = "multilabel"


@dataclass(frozen=True)
class DatasetSpec:
    """Stable identity and expected shape of one benchmark dataset."""

    name: str
    task: Task
    source: str
    data_id: Optional[int]
    expected_features: int
    expected_outputs: int
    default_max_samples: Optional[int]
    default_sketch_outputs: int
    loader: str = "openml"
    article_reported_samples: Optional[int] = None
    article_reported_features: Optional[int] = None
    representation: str = ""


@dataclass(frozen=True)
class LoadedDataset:
    """Dense arrays and provenance required by the benchmark shell."""

    spec: DatasetSpec
    features: np.ndarray
    target: np.ndarray
    sample_indices: Optional[np.ndarray] = None
    source_shape: Optional[Tuple[int, int]] = None

    @property
    def n_outputs(self) -> int:
        if self.spec.task is Task.MULTICLASS:
            return int(np.unique(self.target).size)
        return int(self.target.shape[1])


DATASETS: Dict[str, DatasetSpec] = {
    "helena": DatasetSpec(
        name="helena",
        task=Task.MULTICLASS,
        source="OpenML:41169",
        data_id=41169,
        expected_features=27,
        expected_outputs=100,
        default_max_samples=12_000,
        default_sketch_outputs=25,
        article_reported_samples=None,
        article_reported_features=None,
        representation="OpenML Helena, numeric tabular features",
    ),
    "birds": DatasetSpec(
        name="birds",
        task=Task.MULTILABEL,
        source="OpenML:40588",
        data_id=40588,
        expected_features=260,
        expected_outputs=19,
        default_max_samples=None,
        default_sketch_outputs=5,
        article_reported_samples=645,
        article_reported_features=264,
        representation="OpenML Birds v3; 260 model features",
    ),
    "yeast": DatasetSpec(
        name="yeast",
        task=Task.MULTILABEL,
        source="OpenML:40597",
        data_id=40597,
        expected_features=103,
        expected_outputs=14,
        default_max_samples=None,
        default_sketch_outputs=5,
        article_reported_samples=2_417,
        article_reported_features=103,
        representation="OpenML Yeast v1",
    ),
    "genbase": DatasetSpec(
        name="genbase",
        task=Task.MULTILABEL,
        source="OpenML:40591 (genbase v2)",
        data_id=40591,
        expected_features=1_185,
        expected_outputs=27,
        default_max_samples=None,
        default_sketch_outputs=8,
        article_reported_samples=662,
        article_reported_features=1_186,
        representation="OpenML GenBase v2; protein identifier ignored",
    ),
    "mnist": DatasetSpec(
        name="mnist",
        task=Task.MULTICLASS,
        source="OpenML:554 (mnist_784 v1)",
        data_id=554,
        expected_features=784,
        expected_outputs=10,
        default_max_samples=12_000,
        default_sketch_outputs=5,
        article_reported_samples=70_000,
        article_reported_features=784,
        representation="OpenML MNIST 784 raw pixels",
    ),
    "age_prediction": DatasetSpec(
        name="age_prediction",
        task=Task.MULTICLASS,
        source="local article asset: experiments/data/age_pred/fold_0",
        data_id=None,
        expected_features=64,
        expected_outputs=4,
        default_max_samples=12_000,
        default_sketch_outputs=4,
        loader="age_prediction",
        article_reported_samples=150_000,
        article_reported_features=128,
        representation=(
            "available local CoLES-64 asset; union of fold_0 train and test"
        ),
    ),
    "mediamill": DatasetSpec(
        name="mediamill",
        task=Task.MULTILABEL,
        source="LIBSVM Tools MediaMill train/test (original MediaMill data)",
        data_id=None,
        expected_features=120,
        expected_outputs=101,
        default_max_samples=10_000,
        default_sketch_outputs=25,
        loader="mediamill",
        article_reported_samples=43_907,
        article_reported_features=120,
        representation="LIBSVM Tools original MediaMill train/test",
    ),
    "moa": DatasetSpec(
        name="moa",
        task=Task.MULTILABEL,
        source=(
            "SketchBoost public datasets archive: Google Drive "
            "1JBoyc5neSZExcs5qcpk73We9wOvPbXs4"
        ),
        data_id=None,
        expected_features=875,
        expected_outputs=206,
        default_max_samples=12_000,
        default_sketch_outputs=52,
        loader="moa",
        article_reported_samples=23_814,
        article_reported_features=876,
        representation=(
            "Exact SketchBoost LISH MoA train_features/train_targets_scored; "
            "sig_id removed"
        ),
    ),
    "dionis": DatasetSpec(
        name="dionis",
        task=Task.MULTICLASS,
        source="OpenML:41167 (file id 19335690)",
        data_id=41167,
        expected_features=60,
        expected_outputs=355,
        default_max_samples=12_000,
        default_sketch_outputs=89,
        article_reported_samples=416_188,
        article_reported_features=60,
        representation="OpenML Dionis numeric tabular features",
    ),
    "rt_iot2022": DatasetSpec(
        name="rt_iot2022",
        task=Task.MULTICLASS,
        source="UCI:942",
        data_id=942,
        expected_features=81,
        expected_outputs=12,
        default_max_samples=12_000,
        default_sketch_outputs=6,
        loader="uci_rt_iot",
        article_reported_samples=123_117,
        article_reported_features=83,
        representation=(
            "UCI RT-IoT2022 with id.orig_p and id.resp_p removed before encoding"
        ),
    ),
}


def _numeric_features(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    try:
        return values.astype(np.float32)
    except (TypeError, ValueError):
        encoded = np.empty(values.shape, dtype=np.float32)
        for column in range(values.shape[1]):
            raw_column = values[:, column]
            try:
                encoded[:, column] = raw_column.astype(np.float32)
            except (TypeError, ValueError):
                _, codes = np.unique(raw_column.astype(str), return_inverse=True)
                encoded[:, column] = codes.astype(np.float32)
        return encoded


def _binary_targets(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("multilabel target must be a two-dimensional matrix")
    try:
        numeric = values.astype(np.float32)
        unique = np.unique(numeric)
        if np.all(np.isin(unique, (0.0, 1.0))):
            return numeric
    except (TypeError, ValueError):
        pass

    encoded = np.empty(values.shape, dtype=np.float32)
    for column in range(values.shape[1]):
        classes, codes = np.unique(values[:, column].astype(str), return_inverse=True)
        if classes.size != 2:
            raise ValueError(
                f"multilabel target column {column} has {classes.size} values instead of 2"
            )
        encoded[:, column] = codes.astype(np.float32)
    return encoded


def _iterative_indices(
    target: np.ndarray,
    train_size,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    except ImportError as exc:
        raise RuntimeError(
            "iterative-stratification is required for multilabel benchmark splits"
        ) from exc

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        train_size=train_size,
        test_size=(
            target.shape[0] - int(train_size)
            if isinstance(train_size, (int, np.integer))
            else 1 - float(train_size)
        ),
        random_state=seed,
    )
    dummy = np.zeros((target.shape[0], 1), dtype=np.uint8)
    return next(splitter.split(dummy, target))


def _subsample_indices(
    target: np.ndarray,
    task: Task,
    max_samples: Optional[int],
    seed: int,
) -> np.ndarray:
    """Return deterministic source-relative rows for one benchmark subset."""

    if not max_samples or max_samples >= target.shape[0]:
        return np.arange(target.shape[0], dtype=np.int64)
    if max_samples < 2:
        raise ValueError("max_samples must be at least 2")

    if task is Task.MULTICLASS:
        selected, _ = train_test_split(
            np.arange(target.shape[0]),
            train_size=max_samples,
            random_state=seed,
            stratify=target,
        )
    else:
        selected, _ = _iterative_indices(target, max_samples, seed)
    return np.asarray(selected, dtype=np.int64)


def _load_openml(spec: DatasetSpec, cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    dataset = fetch_openml(
        data_id=spec.data_id,
        as_frame=False,
        data_home=str(cache_dir / "openml"),
    )
    features = _numeric_features(dataset.data)
    if spec.task is Task.MULTICLASS:
        target = LabelEncoder().fit_transform(np.asarray(dataset.target)).astype(np.int32)
    else:
        target = _binary_targets(np.asarray(dataset.target))
    return features, target


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    """Write a local dataset cache without publishing partial content."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


MOA_ARCHIVE_SHA256 = (
    "c6c5fe9499464c42453e042d9ae92f5aad849bf6093056933608208461d2d678"
)
MOA_FILE_SHA256 = {
    "train_features.csv": (
        "890c6c9a043e97228bc937b643e515bc3e03c889e02910acc435e10326aeb15b"
    ),
    "train_targets_scored.csv": (
        "c4f5d4739ac0db400596367c56674743214ab3eb6ceb5e8615287ab96b436811"
    ),
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_moa(
    features_frame: pd.DataFrame,
    target_frame: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the exact SketchBoost preprocessing to aligned LISH MoA rows."""

    required = {"sig_id", "cp_type", "cp_time", "cp_dose"}
    missing = required - set(features_frame.columns)
    if missing:
        raise ValueError(f"MoA features miss columns: {sorted(missing)}")
    if "sig_id" not in target_frame.columns:
        raise ValueError("MoA targets miss sig_id")
    if features_frame["sig_id"].duplicated().any():
        raise ValueError("MoA features contain duplicate sig_id values")
    if target_frame["sig_id"].duplicated().any():
        raise ValueError("MoA targets contain duplicate sig_id values")

    data = features_frame.copy()
    data["cp_type"] = data["cp_type"] == "ctl_vehicle"
    data["cp_dose"] = data["cp_dose"] == "D1"
    features = data.drop("sig_id", axis=1).to_numpy(dtype=np.float32, copy=True)
    aligned = target_frame.set_index("sig_id").reindex(data["sig_id"].to_numpy())
    if aligned.isnull().any().any():
        raise ValueError("MoA targets do not align one-to-one with feature sig_id values")
    target = aligned.to_numpy(dtype=np.float32, copy=True)
    return features, target


def _load_moa(cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load the exact public SketchBoost MoA files and cache normalized arrays."""

    cache_path = cache_dir / "moa" / "sketchboost_lish_moa_scored_v1.npz"
    source_dir = cache_dir / "sketchboost-source" / "data" / "lish_moa"
    paths = {name: source_dir / name for name in MOA_FILE_SHA256}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Exact SketchBoost MoA source files are missing: " + ", ".join(missing)
        )
    for name, path in paths.items():
        actual = _file_sha256(path)
        if actual != MOA_FILE_SHA256[name]:
            raise ValueError(
                f"MoA source checksum mismatch for {name}: {actual}"
            )

    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            metadata_matches = all(
                key in cached.files
                and str(cached[key]) == expected
                for key, expected in (
                    ("features_source_sha256", MOA_FILE_SHA256["train_features.csv"]),
                    ("targets_source_sha256", MOA_FILE_SHA256["train_targets_scored.csv"]),
                )
            )
            if metadata_matches:
                return cached["features"].copy(), cached["target"].copy()

    features, target = _prepare_moa(
        pd.read_csv(paths["train_features.csv"]),
        pd.read_csv(paths["train_targets_scored.csv"]),
    )
    spec = DATASETS["moa"]
    expected_shape = (spec.article_reported_samples, spec.expected_features)
    if features.shape != expected_shape:
        raise ValueError(f"MoA features have shape {features.shape}; expected {expected_shape}")
    if target.shape != (spec.article_reported_samples, spec.expected_outputs):
        raise ValueError(
            f"MoA targets have shape {target.shape}; expected "
            f"{(spec.article_reported_samples, spec.expected_outputs)}"
        )
    _atomic_npz(
        cache_path,
        features=features,
        target=target,
        features_source_sha256=np.asarray(
            MOA_FILE_SHA256["train_features.csv"]
        ),
        targets_source_sha256=np.asarray(
            MOA_FILE_SHA256["train_targets_scored.csv"]
        ),
    )
    return features, target


def _load_age_prediction(cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load the exact local CoLES asset that accompanied the article code."""

    cache_path = cache_dir / "age_prediction" / "coles64_fold0_union.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return cached["features"], cached["target"]

    repository_root = cache_dir.resolve().parents[1]
    source_dir = repository_root / "experiments" / "data" / "age_pred" / "fold_0"
    parts = []
    for filename in ("emb_train.csv", "emb_test.csv"):
        path = source_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Age Prediction article asset is missing: {path}"
            )
        parts.append(pd.read_csv(path))
    frame = pd.concat(parts, ignore_index=True)
    feature_columns = sorted(
        column for column in frame.columns if column.startswith("emb_")
    )
    if len(feature_columns) != DATASETS["age_prediction"].expected_features:
        raise ValueError(
            "Age Prediction local asset has "
            f"{len(feature_columns)} embedding columns; expected "
            f"{DATASETS['age_prediction'].expected_features}"
        )
    if frame["client_id"].duplicated().any():
        raise ValueError("Age Prediction fold_0 union contains duplicate clients")
    features = frame[feature_columns].to_numpy(dtype=np.float32, copy=True)
    target = LabelEncoder().fit_transform(frame["bins"].to_numpy()).astype(np.int32)
    _atomic_npz(cache_path, features=features, target=target)
    return features, target


def _load_rt_iot(cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load and cache RT-IoT2022 with the legacy leakage guard applied."""

    cache_path = cache_dir / "rt_iot2022" / "uci942_without_endpoint_ports.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return cached["features"], cached["target"]

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError("ucimlrepo is required for RT-IoT2022") from exc

    dataset = fetch_ucirepo(id=DATASETS["rt_iot2022"].data_id)
    features, target = _prepare_rt_iot(
        dataset.data.features,
        dataset.data.targets,
    )
    _atomic_npz(cache_path, features=features, target=target)
    return features, target


def _prepare_rt_iot(
    frame: pd.DataFrame,
    target_values,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the registered RT-IoT leakage guard and deterministic encoding."""

    frame = frame.copy()
    dropped = ("id.orig_p", "id.resp_p")
    missing = [column for column in dropped if column not in frame.columns]
    if missing:
        raise ValueError(
            "RT-IoT2022 no longer exposes the registered endpoint columns: "
            + ", ".join(missing)
        )
    frame = frame.drop(columns=list(dropped))
    features = _numeric_features(frame.to_numpy())
    target_values = np.asarray(target_values).reshape(-1)
    target = LabelEncoder().fit_transform(target_values).astype(np.int32)
    return features, target


MEDIAMILL_BASE_URL = (
    "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/"
    "multilabel/mediamill"
)
MEDIAMILL_FILES = ("train-exp1.svm.bz2", "test-exp1.svm.bz2")


def _download(url: str, destination: Path) -> None:
    """Stream one dataset file and publish it atomically after completion."""
    partial = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
    partial.replace(destination)


def _labels_to_indicator(labels, n_outputs: int) -> sparse.csr_matrix:
    """Convert LIBSVM multi-label tuples into a fixed-width indicator matrix."""
    observed = [int(label) for row in labels for label in row]
    if not observed:
        raise ValueError("MediaMill label matrix is empty")
    minimum, maximum = min(observed), max(observed)
    if minimum >= 0 and maximum < n_outputs:
        offset = 0
    elif minimum >= 1 and maximum <= n_outputs:
        offset = 1
    else:
        raise ValueError(
            f"MediaMill labels span [{minimum}, {maximum}], expected 0- or 1-based "
            f"indices for {n_outputs} outputs"
        )

    rows = []
    columns = []
    for row_index, row_labels in enumerate(labels):
        rows.extend([row_index] * len(row_labels))
        columns.extend(int(label) - offset for label in row_labels)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix(
        (data, (rows, columns)),
        shape=(len(labels), n_outputs),
        dtype=np.float32,
    )


def _load_mediamill(cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    dataset_dir = cache_dir / "mediamill"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    feature_parts = []
    all_labels = []
    for filename in MEDIAMILL_FILES:
        path = dataset_dir / filename
        if not path.exists():
            _download(f"{MEDIAMILL_BASE_URL}/{filename}", path)
        features, labels = load_svmlight_file(
            path,
            multilabel=True,
            n_features=DATASETS["mediamill"].expected_features,
            dtype=np.float32,
        )
        feature_parts.append(features)
        if not any(len(row) for row in labels):
            raise ValueError(f"MediaMill label matrix is empty in {filename}")
        all_labels.extend(labels)
    # Both files share one schema. Prefer the original zero-based convention
    # when neither endpoint is present in the combined set of labels.
    targets = _labels_to_indicator(all_labels, DATASETS["mediamill"].expected_outputs)
    return sparse.vstack(feature_parts, format="csr"), targets


def load_benchmark_dataset(
    name: str,
    max_samples: Optional[int] = None,
    dataset_seed: int = 42,
    cache_dir: Path = Path("data/benchmarks"),
) -> LoadedDataset:
    """Load, validate, subset, and densify one registered dataset."""
    try:
        spec = DATASETS[name]
    except KeyError as exc:
        raise ValueError(f"unknown dataset: {name}") from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    if spec.loader == "openml":
        raw_features, raw_target = _load_openml(spec, cache_dir)
    elif spec.loader == "mediamill":
        raw_features, raw_target = _load_mediamill(cache_dir)
    elif spec.loader == "age_prediction":
        raw_features, raw_target = _load_age_prediction(cache_dir)
    elif spec.loader == "uci_rt_iot":
        raw_features, raw_target = _load_rt_iot(cache_dir)
    elif spec.loader == "moa":
        raw_features, raw_target = _load_moa(cache_dir)
    else:
        raise ValueError(
            f"unsupported loader {spec.loader!r} for dataset: {name}"
        )

    target = (
        np.asarray(raw_target)
        if spec.task is Task.MULTICLASS
        else _binary_targets(raw_target.toarray() if hasattr(raw_target, "toarray") else raw_target)
    )
    sample_indices = np.arange(raw_features.shape[0], dtype=np.int64)
    source_shape = (int(raw_features.shape[0]), int(raw_features.shape[1]))
    sample_limit = spec.default_max_samples if max_samples is None else max_samples

    # Select source-relative rows before densifying sparse features.
    selected = _subsample_indices(target, spec.task, sample_limit, dataset_seed)
    raw_features = raw_features[selected]
    target = target[selected]
    sample_indices = sample_indices[selected]

    features = raw_features.toarray() if hasattr(raw_features, "toarray") else raw_features
    features = _numeric_features(features)

    if features.shape[1] != spec.expected_features:
        raise ValueError(
            f"{name} has {features.shape[1]} features; expected {spec.expected_features}"
        )
    n_outputs = int(np.unique(target).size) if spec.task is Task.MULTICLASS else target.shape[1]
    if n_outputs != spec.expected_outputs:
        raise ValueError(f"{name} has {n_outputs} outputs; expected {spec.expected_outputs}")
    return LoadedDataset(
        spec=spec,
        features=features,
        target=target,
        sample_indices=sample_indices,
        source_shape=source_shape,
    )


SPLIT_MODES = ("historical_rows", "feature_groups")


def _rt_groups(dataset, subset_indices=None):
    """Compare entire encoded vectors exactly, independent of labels or input order."""
    if dataset.spec.name != "rt_iot2022":
        raise ValueError("feature_groups is defined only for rt_iot2022")
    X = dataset.features.copy(order="C")
    n = len(X)
    if not n or X.ndim != 2 or not X.shape[1] or X.dtype.kind not in "iuf" or dataset.target.shape != (n,):
        raise ValueError("expected numeric feature vectors and one label per row")
    ids = np.arange(n) if dataset.sample_indices is None else np.asarray(dataset.sample_indices)
    if ids.shape != (n,) or ids.dtype.kind not in "iu" or np.unique(ids).size != n:
        raise ValueError("sample_indices must contain one unique integer ID per row")
    if X.dtype.kind == "f":
        X[X == 0] = 0  # Canonicalize signed zeros and missing values before byte comparison.
        X[np.isnan(X)] = np.nan
    packed = X.view(np.dtype((np.void, X.strides[0]))).ravel()
    _, groups = np.unique(packed, return_inverse=True)
    rows = np.arange(n) if subset_indices is None else np.asarray(subset_indices)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
            or rows.min() < 0 or rows.max() >= n or np.unique(rows).size != rows.size):
        raise ValueError("subset_indices must identify unique rows in the dataset")
    if subset_indices is not None and np.isin(groups, groups[rows]).sum() != rows.size:
        raise ValueError("subset_indices contains a partial group")
    return rows[np.argsort(ids[rows])], ids, groups.astype(np.int64), X


def _grouped_indices(dataset, seed, test_size, subset_indices):
    """Greedy holdout. Keep all classes in train, then seek test support and size."""
    rows, _, groups, _ = _rt_groups(dataset, subset_indices)
    unique, local = np.unique(groups[rows], return_inverse=True)
    labels, y = np.unique(dataset.target[rows], return_inverse=True)
    counts = np.zeros((len(unique), len(labels)), dtype=np.int64)
    np.add.at(counts, (local, y), 1)
    total = counts.sum(axis=0)
    sizes = counts.sum(axis=1)
    selected = np.zeros(len(unique), dtype=bool)
    held = np.zeros_like(total)
    # Break ties reproducibly in canonical group order. Start with rare classes.
    order = np.random.default_rng(seed).permutation(len(unique))
    for label in np.argsort((counts > 0).sum(axis=0)):
        if held[label]:
            continue
        eligible = (counts[:, label] > 0) & np.all(held + counts < total, axis=1)
        candidates = order[eligible[order]]
        if candidates.size:
            i = candidates[np.argmin(sizes[candidates])]
            selected[i] = True
            held += counts[i]
    if not selected.any():
        raise ValueError("no nonempty grouped test preserves every class in training")

    # Reserve room for other classes before allowing an oversize group.
    # Otherwise one repeated vector can consume the whole holdout.
    target = total * test_size
    remaining = len(rows) * test_size - held.sum()
    largest_first = order[np.argsort(-sizes[order], kind="stable")]
    smallest_first = order[np.argsort(sizes[order], kind="stable")]
    for stage, candidates in (("within_targets", largest_first),
                              ("balance", smallest_first), ("size", smallest_first)):
        for i in candidates:
            if remaining <= 0:
                break
            if selected[i] or abs(remaining - sizes[i]) >= remaining:
                continue
            proposed = held + counts[i]
            if np.any(proposed >= total):
                continue
            if stage == "within_targets" and np.any((counts[i] > 0) & (proposed > target)):
                continue
            if stage == "balance" and np.abs(target - proposed).sum() >= np.abs(target - held).sum():
                continue
            selected[i] = True
            held = proposed
            remaining -= sizes[i]
    mask = selected[local]
    return rows[~mask], rows[mask]


def rt_iot_split_metadata(dataset, train_indices, test_indices, *, split_mode, test_size,
                          subset_indices=None):
    """Return per-row group IDs for NPZ and audit details for the exact saved split."""
    rows, ids, groups, X = _rt_groups(dataset, subset_indices)
    train, test = np.asarray(train_indices), np.asarray(test_indices)
    if split_mode not in SPLIT_MODES or not 0 < test_size < 1:
        raise ValueError("invalid split_mode or test_size")
    if (any(p.ndim != 1 or not p.size or p.dtype.kind not in "iu" for p in (train, test))
            or not np.array_equal(np.sort(np.concatenate((train, test))), np.sort(rows))):
        raise ValueError("train and test must partition the requested rows")
    shared = np.intersect1d(groups[train], groups[test])
    if shared.size and split_mode == "feature_groups":
        raise ValueError("feature_groups split contains shared groups")
    labels, codes = np.unique(dataset.target, return_inverse=True)
    train_counts = np.bincount(codes[train], minlength=len(labels))
    test_counts = np.bincount(codes[test], minlength=len(labels))
    fraction = len(test) / len(rows)
    limitations = []
    if shared.size:
        limitations.append("Test includes feature vectors seen in training.")
    if fraction != test_size:
        limitations.append("Actual test fraction differs from the requested fraction.")
    if np.any(test_counts == 0):
        limitations.append("Class-specific test metrics lack support for missing classes.")
    if np.any(train_counts == 0):
        limitations.append("Some classes are absent from training.")
    return groups, {
        "split_mode": split_mode, "requested_test_fraction": float(test_size),
        "actual_test_fraction": fraction, "class_labels": labels.tolist(),
        "train_class_counts": train_counts.tolist(), "test_class_counts": test_counts.tolist(),
        "n_groups": int(np.unique(groups[rows]).size), "shared_groups": int(shared.size),
        "seen_test_rows": int(np.isin(groups[test], shared).sum()),
        "groups_sha256": array_fingerprint(ids[rows], groups[rows], X[rows]),
        "split_sha256": array_fingerprint(ids[train], ids[test]),
        "limitations": limitations,
    }


def split_benchmark_indices(dataset: LoadedDataset, seed: int, test_size: float = 0.2,
                            *, split_mode: str = "historical_rows", subset_indices=None):
    """Return positions in dataset, including when subdividing outer training groups."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must satisfy 0 < test_size < 1")
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"unknown split_mode: {split_mode}")
    if split_mode == "feature_groups":
        return _grouped_indices(dataset, seed, test_size, subset_indices)
    if subset_indices is not None:
        raise ValueError("subset_indices requires feature_groups")
    if dataset.spec.task is Task.MULTICLASS:
        return train_test_split(np.arange(dataset.features.shape[0]),
                                test_size=test_size, random_state=seed,
                                stratify=dataset.target)
    return _iterative_indices(dataset.target, 1 - test_size, seed)


def split_benchmark_dataset(
    dataset: LoadedDataset,
    seed: int,
    test_size: float = 0.2,
    *,
    split_mode: str = "historical_rows",
    subset_indices=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Materialize the same ordered rows as the reproducible index split."""
    train_indices, test_indices = split_benchmark_indices(
        dataset, seed, test_size, split_mode=split_mode, subset_indices=subset_indices
    )
    return (
        dataset.features[train_indices],
        dataset.features[test_indices],
        dataset.target[train_indices],
        dataset.target[test_indices],
    )
