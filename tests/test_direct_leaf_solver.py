import numpy as np
import pytest
from hypothesis import example, given, settings
from test_online_leaf_core import projection_cases
from experiments.direct_leaf_solver import direct_newton
from experiments.online_leaf_core import weighted_projection


@given(projection_cases())
@example(case=(
    np.array([[0., 1., .10240000229597081], [0., 0., 1.]]),
    np.array([[1., 1., .5], [1., 1., 1.]]),
    np.linalg.qr([[1., 0., 0.], [.5, 1., 0.], [np.sqrt(5) * 1e-5, 0., 1.]])[0][:, :1].astype(np.float32),
    .5,
))
@settings(max_examples=65,deadline=None)
def test_direct_GH_equals_weighted_projection_at_same_basis_and_support(case):
    target,d,b,fraction=case
    eta=.1
    g=-target*d/eta
    # Use the same FP64 input as the study. A round trip through g can
    # change the last bit and move a factor across an FP32 midpoint.
    target = -eta * g / d
    saved=[a.copy() for a in (g,d,b)]
    reference=weighted_projection(target,d,b,fraction)
    actual=direct_newton(g,d,b,eta,reference.rows,reference.columns,block_size=2)
    np.testing.assert_allclose(actual.decoded(b),reference.decoded(b),atol=2e-6,rtol=2e-6)
    assert abs(actual.weighted_error-reference.weighted_error)<=1e-7*(1+reference.weighted_error)
    for before,after in zip(saved,(g,d,b)): np.testing.assert_array_equal(before,after)


def test_full_rank_and_singular_complement_and_all_support():
    g=np.array([[1.,-3.,2.],[.5,.2,-1.]])
    d=np.array([[.2,2.,4.],[2.,.1,.5]])
    target=-.1*g/d
    full=direct_newton(g,d,np.eye(3),.1)
    np.testing.assert_allclose(full.decoded(np.eye(3)),target,atol=1e-8,rtol=1e-6)
    b=np.eye(3)[:,:2]
    rows=np.repeat(np.arange(2),3)
    cols=np.tile(np.arange(3),2)
    all_free=direct_newton(g,d,b,.1,rows,cols)
    np.testing.assert_allclose(all_free.decoded(b),target,atol=1e-8,rtol=1e-6)
    singular=direct_newton(g,d,b,.1,np.array([0,1]),np.array([0,0]))
    assert np.isfinite(singular.decoded(b)).all()
    np.testing.assert_array_equal(singular.coefficients[:,0],0)


def test_fixed_support_matches_independent_explicit_design_lstsq():
    rng=np.random.default_rng(3)
    b=np.linalg.qr(rng.normal(size=(6,3)))[0]
    g=rng.normal(size=(2,6))
    d=rng.uniform(.3,4,size=g.shape)
    rows,cols=np.array([0,0,1]),np.array([2,4,3])
    actual=direct_newton(g,d,b,.2,rows,cols)
    for leaf in range(2):
        support=cols[rows==leaf]
        design=np.column_stack((b,np.eye(6)[:,support]))
        root=np.sqrt(d[leaf])
        solved=np.linalg.lstsq(root[:,None]*design,root*(-.2*g[leaf]/d[leaf]),rcond=1e-12)[0]
        np.testing.assert_allclose(actual.decoded(b)[leaf],design@solved,atol=2e-7,rtol=1e-6)


@pytest.mark.parametrize('bad',['duplicate','negative','float_index','eta','diagonal','block'])
def test_domain_rejection(bad):
    g,d,b=np.ones((2,3)),np.ones((2,3)),np.eye(3)[:,:2]
    eta,rr,cc,block=.1,np.array([0]),np.array([1]),8
    if bad=='duplicate': rr,cc=np.array([0,0]),np.array([1,1])
    if bad=='negative': rr=np.array([-1])
    if bad=='float_index': rr=np.array([0.])
    if bad=='eta': eta=0
    if bad=='diagonal': d[0,0]=0
    if bad=='block': block=True
    with pytest.raises(ValueError): direct_newton(g,d,b,eta,rr,cc,block)


def cancellation_case(leaves):
    # Removing columns 1, 2, 3 and 6 leaves a nearly singular 3x3 design.
    basis = np.array([
        [-.89442718, 0., 0.],
        [0., -.89442718, .120385855],
        [0., 0., -.963086843],
        [-.44721359, 0., 0.],
        [0., -.44721359, -.240771711],
        [0., 0., -9.63086859e-6],
        [0., 0., 0.],
    ], dtype=np.float32)
    target = np.zeros((leaves, 7))
    target[-1] = [1., 0., 1., 0., 1., .5, 1.]
    diagonal = np.ones_like(target)
    diagonal[-1] = [1., .5, .25, 1., 3.1995184524688702, .5, 1.]
    return target, diagonal, basis


@pytest.mark.parametrize('leaves, tail_scale', [(3, 1), (11, 1), (3, 32)])
def test_ill_conditioned_refit_matches_stored_solution_across_blocks(leaves, tail_scale):
    target, diagonal, basis = cancellation_case(leaves)
    if tail_scale != 1:
        basis[5, 2] *= tail_scale
        target[-1, 5] = .375
    fraction = .2 if leaves == 3 else 4.25 / target.size
    projection = weighted_projection(target, diagonal, basis, fraction)
    support = np.array([1, 2, 3, 6])
    np.testing.assert_array_equal(projection.columns, support)
    np.testing.assert_array_equal(projection.rows, np.full(4, leaves - 1))

    # Solve the square system on the remaining outputs independently.
    # Stored predictions include rounding of *both* factors, not just the sum.
    free = [0, 4, 5]
    b = basis.astype(float)
    exact = np.linalg.solve(b[free], target[-1, free])
    stored = exact.astype(np.float32)
    expected = b @ stored
    expected[support] += (target[-1, support] - expected[support]).astype(np.float32)
    np.testing.assert_array_equal(projection.coefficients[-1], stored)
    np.testing.assert_allclose(projection.decoded(b)[-1], expected, atol=2e-6, rtol=2e-6)
    gradient = -target * diagonal / .1
    for block in (1, 2, 8, leaves):
        step = direct_newton(gradient, diagonal, basis, .1, projection.rows,
                             projection.columns, block_size=block)
        np.testing.assert_array_equal(step.coefficients[-1], stored)
        np.testing.assert_array_equal(step.rows, projection.rows)
        np.testing.assert_array_equal(step.columns, projection.columns)
        np.testing.assert_allclose(step.decoded(b), projection.decoded(b), atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(step.weighted_error, np.sum(diagonal[-1] * (expected - target[-1])**2),
                                   rtol=2e-6, atol=1e-12)


@pytest.mark.parametrize('tail, retained', [(5e-7, False), (2e-6, True)])
def test_fixed_support_preserves_relative_cutoff_of_normal_matrix(tail, retained):
    basis = np.array([[1., 0.], [0., tail], [0., np.sqrt(1 - tail**2)]])
    step = direct_newton(np.array([[0., -1., 0.]]), np.ones((1, 3)),
                         basis, 1., [0], [2])
    np.testing.assert_allclose(step.decoded(basis)[0, 1], float(retained), atol=2e-6)


def test_step_uses_same_target_at_float32_rounding_midpoint():
    # Reconstructing the response from D * target vs -eta * gradient differs
    # by one FP64 ulp here. Coefficient rounding then changes two corrections.
    basis = np.array([[2 / np.sqrt(5)], [1 / np.sqrt(5)], [1e-4]], np.float32)
    diagonal = np.array([[1., 1., .3]])
    gradient = np.array([[0., -10., -.1536000052750108]])
    target = -.1 * gradient / diagonal
    projection = weighted_projection(target, diagonal, basis, 2 / 3)
    np.testing.assert_array_equal(projection.columns, [0, 1])
    step = direct_newton(gradient, diagonal, basis, .1, projection.rows, projection.columns)
    np.testing.assert_allclose(step.decoded(basis), projection.decoded(basis), rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize('bad_factor', ['coefficient', 'residual'])
def test_nonrepresentable_fixed_support_is_rejected(bad_factor):
    basis = np.array([[2 / np.sqrt(5)], [1 / np.sqrt(5)], [1e-41]], np.float32)
    target = np.array([[0., 1., .1]])
    if bad_factor == 'residual':
        target[0] = [1e39, 0., 0.]
    # The caller fixed the support. Silently dropping it or returning NaN
    # would make this comparison meaningless.
    with pytest.raises(ValueError, match='float32'):
        direct_newton(-target, np.ones_like(target), basis, 1., [0, 0], [0, 1])


def test_projection_refits_after_dropping_zero_sparse_correction():
    # The first sparse correction vanishes. Restoring that coordinate changes
    # the largest singular value and thus the relative cutoff for output 5.
    design = np.eye(8)
    design[2, 0] = design[3, 1] = .5
    design[4, 0] = .1
    design[5, 1] = 2e-7
    basis = np.linalg.qr(design)[0][:, :2].astype(np.float32)
    weights = np.ones((1, 8))
    gradient = np.array([[0., 0., -10., -10., 0., -1., 0., 0.]])
    target = -.1 * gradient / weights
    projected = weighted_projection(target, weights, basis, .5)
    assert np.all(projected.values != 0)
    assert 0 not in projected.columns
    direct = direct_newton(gradient, weights, basis, .1, projected.rows, projected.columns)
    np.testing.assert_allclose(projected.decoded(basis), direct.decoded(basis),
                               atol=2e-6, rtol=2e-6)
    # After the cutoff, only the sparse updates in columns 2 and 3 remain.
    np.testing.assert_allclose(projected.decoded(basis), [[0., 0., 1., 1., 0., 0., 0., 0.]],
                               atol=2e-6, rtol=2e-6)
    assert projected.weighted_error == pytest.approx(.01)
