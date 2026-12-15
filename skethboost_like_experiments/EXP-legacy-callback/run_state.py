"""Identify the actual training inputs before a run may reuse any completed fold."""

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from omegaconf import OmegaConf


def canonical_arm(arm):
    # Old labels may occur in schedules and logs. They do not prove provenance.
    return {"legacy_gate": "unsigned", "legacy_callback": "signed"}.get(arm, arm)


def digest(value):
    encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def source_digest():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    files = [here / "run.py", here / "run_state.py", root / "experiments" / "reproducibility.py"]
    for folder in (root / "py_boost", root / "experiments" / "core"):
        files.extend(folder.rglob("*.py"))
    return digest({p.relative_to(root).as_posix(): file_digest(p) for p in files})


def environment():
    packages = {}
    for package in ("numpy", "scipy", "scikit-learn", "joblib", "mlflow", "hydra-core",
                    "omegaconf", "numba", "cupy", "cupy-cuda11x", "cupy-cuda12x", "cupy-cuda13x"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    result = dict(python=platform.python_version(), system=platform.system(), packages=packages)
    try:
        import cupy
    except ImportError:
        return result  # CPU journal tests
    runtime = cupy.cuda.runtime
    try:
        if runtime.getDeviceCount():
            device = runtime.getDeviceProperties(runtime.getDevice())
            result.update(cuda_driver=runtime.driverGetVersion(), cuda_runtime=runtime.runtimeGetVersion(),
                          device=str(device["name"]))
    except runtime.CUDARuntimeError:
        result["device"] = "unavailable"
    return result


def settings(cfg):
    values = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    # Location is not identity. Identical processed inputs can be moved.
    return {k: v for k, v in values.items() if k not in ("data", "output", "resume", "plan_only")}


def prepare_inputs(cfg, directory):
    import joblib
    import numpy as np
    from sklearn.model_selection import KFold, train_test_split
    from experiments.reproducibility import array_fingerprint

    meta = directory / "data_info.pkl"
    fingerprints = {"data_info": file_digest(meta)}
    info = joblib.load(meta)
    inputs = {}
    for name in cfg.datasets:
        features, target = (directory / info[name][k] for k in ("data", "target"))
        hashes = dict(data=file_digest(features), target=file_digest(target))
        X, y = joblib.load(features), joblib.load(target)
        if len(X) != len(y):
            raise ValueError(f"{name}: features and targets differ in length")
        development, test = train_test_split(
            np.arange(len(y)), test_size=cfg.test_fraction, random_state=cfg.seed)
        splitter = KFold(cfg.n_splits, shuffle=True, random_state=cfg.seed)
        folds = {i: (development[a], development[b]) for i, (a, b) in
                 enumerate(splitter.split(development)) if i in cfg.protocol.folds}
        hashes["test"] = array_fingerprint(test)
        hashes["folds"] = {str(i): array_fingerprint(train, val) for i, (train, val) in folds.items()}
        fingerprints[name] = hashes
        inputs[name] = X, y, test, folds
    return inputs, fingerprints


def initialize(output, cfg, schedule, revision, fingerprints):
    """Seal a new run, or verify its contract without modifying any saved files."""
    identity = dict(schema=1, revision=revision, source=source_digest(), inputs=fingerprints,
                    environment=environment(), settings=settings(cfg), schedule_sha256=digest(schedule))
    manifest = output / "manifest.json"
    config_path = output / "config.yaml"
    schedule_path = output / "schedule.json"
    log = output / "folds.jsonl"
    if not cfg.resume:
        output.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, config_path, resolve=True)
        schedule_path.write_text(json.dumps(schedule, indent=2), encoding="utf-8")
        manifest.write_text(json.dumps(identity, indent=2, allow_nan=False), encoding="utf-8")
        log.touch(exist_ok=False)
    else:
        for path in (manifest, config_path, schedule_path, log, output / "mlflow.db"):
            if not path.is_file() or (path != log and not path.stat().st_size):
                raise ValueError(f"Cannot resume without {path.name}. Use a fresh output directory.")
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved != identity:
            changed = [key for key in identity if not isinstance(saved, dict) or saved.get(key) != identity[key]]
            raise ValueError(f"Incompatible run manifest: {', '.join(changed)}. Use a fresh output directory.")
        if settings(OmegaConf.load(config_path)) != identity["settings"]:
            raise ValueError("Saved configuration does not match the run manifest")
        saved_schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
        if [(ds, fold, canonical_arm(arm), t) for ds, fold, arm, t in saved_schedule] != schedule:
            raise ValueError("Saved schedule does not match the run manifest")
    return digest(identity)


def completed_folds(output, schedule, identity, client):
    """Only one finished MLflow attempt with a matching row and trace can satisfy a key."""
    from mlflow.entities import ViewType

    experiment = client.get_experiment_by_name("legacy_callback_ablation")
    if experiment is None or experiment.lifecycle_stage != "active":
        raise ValueError("Missing or deleted MLflow experiment")
    # A crash can also occur after MLflow finishes but before JSONL is appended.
    finished = {}
    token = None
    while True:
        page = client.search_runs([experiment.experiment_id], "attributes.status = 'FINISHED'",
                                  run_view_type=ViewType.ALL, page_token=token)
        finished.update((run.info.run_id, run) for run in page)
        token = page.token
        if not token:
            break

    expected, completed, attempts = set(schedule), set(), set()
    with (output / "folds.jsonl").open(encoding="utf-8") as log:
        for number, line in enumerate(log, 1):
            if not line.endswith("\n"):
                raise ValueError(f"Incomplete fold record on line {number}")
            row = json.loads(line)
            try:
                key = (row["dataset"], row["fold"], canonical_arm(row["arm"]), row["threshold"])
                run_id = row["mlflow_run_id"]
                status = row["status"]
            except (TypeError, KeyError) as exc:
                raise ValueError(f"Invalid fold record on line {number}") from exc
            if (key not in expected or not run_id or run_id in attempts or key in completed
                    or row.get("manifest_sha256") != identity or status not in ("failed", "completed")):
                raise ValueError(f"Unexpected or duplicate fold record on line {number}")
            attempts.add(run_id)
            if status == "failed":
                continue
            trace = output / row.get("trace", "")
            if (trace.parent != output or not trace.is_file()
                    or file_digest(trace) != row.get("trace_sha256")):
                raise ValueError(f"Missing or incompatible trace for {key}")
            run = finished.pop(run_id, None)
            metadata = {"dataset", "fold", "arm", "threshold", "mlflow_run_id", "manifest_sha256",
                        "status", "trace", "trace_sha256"}
            metrics = {f"{k}_fold_{row['fold']}": v for k, v in row.items() if k not in metadata}
            normalized = dict(row, arm=key[2])
            if (run is None or run.info.lifecycle_stage != "active"
                    or run.data.tags.get("fold_sha256") != digest(normalized)
                    or not metrics or run.data.metrics != metrics
                    or any(run.data.params.get(k) != str(normalized[k]) for k in ("dataset", "fold", "arm"))
                    or run.data.params.get("stabilization_threshold") != str(row["threshold"])):
                raise ValueError(f"Unverified MLflow attempt for {key}")
            completed.add(key)
    if finished:
        raise ValueError("Finished MLflow attempts are missing from folds.jsonl")
    return completed
