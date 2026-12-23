"""Prepare Helena and verify both training datasets against the recorded array and split fingerprints."""

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.datasets import fetch_openml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.feature_sampling_benchmark import fold_zero, load_data
from experiments.reproducibility import array_fingerprint


def main():
    expected = json.loads((HERE / "evidence/manifest.json").read_text())["datasets"]
    data = ROOT / "sketchboost-paper/data"
    helena = data / expected["helena"]["csv"]
    otto = data / expected["otto"]["csv"]
    if not otto.is_file():
        raise SystemExit(f"Place the Otto competition train.csv at {otto} first.")
    if not helena.is_file():
        dataset = fetch_openml(data_id=41169, as_frame=True)
        frame = dataset.data.assign(**{"class": dataset.target.astype(np.int32)})
        if (
            array_fingerprint(
                dataset.data.to_numpy(np.float32), frame["class"].to_numpy(np.int32)
            )
            != expected["helena"]["dataset_fingerprint"]
        ):
            raise ValueError("OpenML Helena differs from the measured data")
        helena.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(helena, index=False)
    for name, metadata in expected.items():
        features, target = load_data(name)
        indices = fold_zero(len(target))
        if (array_fingerprint(features, target), array_fingerprint(*indices)) != (
            metadata["dataset_fingerprint"],
            metadata["split_fingerprint"],
        ):
            raise ValueError(f"{name}: arrays or split differ from the measured run")
        print(
            f"{name}: verified {features.shape}, train/validation/test {tuple(map(len, indices))}"
        )


if __name__ == "__main__":
    main()
