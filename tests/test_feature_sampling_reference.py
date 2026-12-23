import numpy as np
import pytest

pytest.importorskip("cupy")
from experiments.feature_sampling_reference import node_metrics


def test_node_metrics_accounts_for_ties_zero_gains_and_repeated_masks():
    gains = np.array([[2, 2, 1], [0, 0, 0], [1, 3, 0]])
    np.testing.assert_array_equal(node_metrics(gains, [[0, 1, 2]]), [0, 2])
    np.testing.assert_array_equal(node_metrics(gains, [[0], [2]]), [3, .5])
