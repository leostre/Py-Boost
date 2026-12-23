"""Gradient-based feature scores for the SketchBoost histogram shortlist."""


def abs_product(features, gradients):
    return abs(features.T @ gradients)


def _center(columns):
    # Subtracting a reference first also centers constant float columns exactly.
    shifted = columns - columns[:1]
    shifted -= shifted.mean(axis=0)
    return shifted


def abs_centered_product(features, gradients):
    return abs_product(_center(features), _center(gradients))


def abs_correlation(features, gradients):
    features, gradients = _center(features), _center(gradients)
    numerator = abs_product(features, gradients)
    x_norm = (features ** 2).sum(axis=0) ** 0.5
    g_norm = (gradients ** 2).sum(axis=0) ** 0.5
    # Constant columns have a zero numerator and contribute zero.
    return numerator / (x_norm + (x_norm == 0))[:, None] / (g_norm + (g_norm == 0))


FEATURE_SCORES = {
    'topk_product': abs_product,
    'topk_centered_product': abs_centered_product,
    'topk_correlation': abs_correlation,
}
