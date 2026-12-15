"""Pure weighted leaf projection and standalone compact tree assembly."""
from dataclasses import dataclass
from decimal import Decimal,ROUND_CEILING
import numpy as np

from experiments.shared_leaf_basis import LeafEnsemble
from experiments.uniform_threshold_core import ThresholdModel


def residual_rank_allowance(fraction,outputs):
    """ceil(3*f*C) in the decimal configuration's meaning, not binary noise.

    A COO entry stores value + two indices. This is only a nominal byte
    allowance; actual leaf counts, bases and topology still need measurement.
    In particular f=.05,C=100 means15, not ceil(15.000000000000002)=16.
    """
    f = Decimal(str(fraction))
    if (not f.is_finite() or not 0 <= f <= 1 or isinstance(outputs,bool)
            or not isinstance(outputs,(int,np.integer)) or outputs < 1):
        raise ValueError('invalid nominal residual rank budget')
    return int((Decimal(3)*f*int(outputs)).to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class LeafProjection:
    coefficients: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    values: np.ndarray
    weighted_error: float

    def decoded(self, basis):
        out = self.coefficients.astype(float) @ np.asarray(basis, dtype=float).T
        out[self.rows, self.columns] += self.values
        return out


def _solve_weighted_leaves(basis, diagonal, target):
    """Fit sqrt(D) B to sqrt(D) target outside the sparse support.

    Forming B.T D B squares the condition number. With cancelling FP32
    factors, even a change in batch size could then alter the decoded leaf.
    Solve the weighted design one leaf at a time instead.
    """
    solution = np.zeros((len(diagonal), basis.shape[1]))
    for leaf, weights in enumerate(diagonal):
        free = weights > 0
        if not free.any():
            continue  # all outputs are sparse, so the minimum-norm factor is zero
        root = np.sqrt(weights[free])
        design = root[:, None] * basis[free]
        response = root * target[leaf, free]
        # The protocol's relative eigenvalue cutoff 1e-12 on B.T D B
        # corresponds to a singular value cutoff of 1e-6 on sqrt(D) B.
        solution[leaf] = np.linalg.lstsq(design, response, rcond=1e-6)[0]
    return solution


def weighted_projection(target, weights, basis, residual_fraction=0.):
    """Minimize the local diagonal Newton surrogate in span(B), then add L.

    D = leaf Hessian sum + lambda. Target already includes learning rate.
    Choose floor(fraction*M*C) coordinates by D*(target-Ba)^2, then refit a
    with these coordinates removed from the quadratic. Sparse entries restore
    their target values up to storage precision. Round the coefficients
    before computing the FP32 corrections, then compare the stored loss
    with the rank-only alternative. Refit affected leaves when removing
    zero corrections. The initial support selection is greedy.
    """
    v, d, b = (np.asarray(a, dtype=float) for a in (target, weights, basis))
    if (v.ndim != 2 or d.shape != v.shape or b.ndim != 2 or b.shape[0] != v.shape[1]
            or not 1 <= b.shape[1] <= b.shape[0] or min(v.shape) < 1
            or not all(np.isfinite(a).all() for a in (v,d,b)) or np.any(d <= 0)
            or not 0 <= residual_fraction <= 1
            or not np.allclose(b.T@b, np.eye(b.shape[1]), atol=2e-5)):
        raise ValueError('invalid weighted leaf projection')

    rank = _solve_weighted_leaves(b, d, v)
    error = v-rank@b.T
    count = int(np.floor(residual_fraction*v.size))
    keys = np.empty(0, np.int64)
    if count:
        scores = (d*error**2).ravel()
        # Stable row-major tie break and no meaningless zero corrections.
        order = np.argsort(-scores, kind='stable')
        keys = np.sort(order[:count][scores[order[:count]] > 1e-24])

    a = rank.astype(np.float32)
    reconstructed = a.astype(float) @ b.T
    rows, cols = np.unravel_index(keys, v.shape)
    values = np.empty(0, np.float32)
    if len(keys):
        diagonal = d.copy()
        diagonal.ravel()[keys] = 0.
        # A tiny remaining basis entry can yield enormous cancelling factors.
        # Compare stored FP32 predictions per leaf, including residual rounding.
        with np.errstate(over='ignore', invalid='ignore'):
            candidate = _solve_weighted_leaves(b, diagonal, v).astype(np.float32)
            decoded = candidate.astype(float) @ b.T
            values = (v[rows, cols] - decoded[rows, cols]).astype(np.float32)
            # Zero corrections aren't serialized. Returning their coordinates
            # to the fit can change the relative singular value cutoff. Refit
            # only affected leaves until the stored support stops shrinking.
            while np.any(values == 0):
                drop = values == 0
                affected = np.unique(rows[drop])
                diagonal[rows[drop], cols[drop]] = d[rows[drop], cols[drop]]
                rows, cols = rows[~drop], cols[~drop]
                candidate[affected] = _solve_weighted_leaves(b, diagonal[affected], v[affected])
                decoded[affected] = candidate[affected].astype(float) @ b.T
                values = (v[rows, cols] - decoded[rows, cols]).astype(np.float32)
            decoded[rows, cols] += values
            loss = np.sum(d * (v - decoded)**2, axis=1)
        accept = np.isfinite(loss) & (loss <= np.sum(d * (v - reconstructed)**2, axis=1))
        a[accept] = candidate[accept]
        reconstructed[accept] = decoded[accept]
        keep = accept[rows]
        rows, cols, values = rows[keep], cols[keep], values[keep]
    return LeafProjection(a, rows.astype(np.int32), cols.astype(np.int32), values,
                          float(np.sum(d*(v-reconstructed)**2)))


@dataclass(frozen=True)
class TreePart:
    nodes: np.ndarray
    coefficients: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    values: np.ndarray

    @property
    def payload_bytes(self):
        return sum(a.nbytes for a in (self.nodes,self.coefficients,self.rows,self.columns,self.values))

    def decoded(self, basis=None):
        out = self.coefficients.astype(float) if basis is None else self.coefficients.astype(float)@basis.astype(float).T
        out[self.rows,self.columns] += self.values
        return out


def dense_part(nodes, values):
    return TreePart(nodes.copy(),values.copy(),np.empty(0,np.int32),np.empty(0,np.int32),np.empty(0,np.float32))


def project_part(part, weights, basis, residual_fraction):
    p = weighted_projection(part.coefficients, weights, basis, residual_fraction)
    return TreePart(part.nodes,p.coefficients,p.rows,p.columns,p.values)


def compact_topology(nodes, values):
    """Remove native reserved/unreachable leaf slots and remap child pointers."""
    block = np.asarray(nodes,dtype=np.float32).reshape(-1,4).copy()
    ids = np.unique((-block[:,2:][block[:,2:] < 0]-1).astype(int))
    lookup = np.full(len(values),-1,np.int32)
    lookup[ids] = np.arange(len(ids),dtype=np.int32)
    for side in (2,3):
        mask = block[:,side] < 0
        block[mask,side] = -lookup[-block[mask,side].astype(int)-1]-1
    return dense_part(block,np.asarray(values,dtype=np.float32)[ids]), lookup, ids


def stitch(parts, basis, bias, n_features, task, shifts=None):
    if not parts:
        raise ValueError('empty compact ensemble')
    node_offsets = np.r_[0,np.cumsum([len(p.nodes) for p in parts])].astype(np.int64)
    leaf_offsets = np.r_[0,np.cumsum([len(p.coefficients) for p in parts])].astype(np.int64)
    b = np.empty((0,0),np.float32) if basis is None else np.asarray(basis,dtype=np.float32)
    base = LeafEnsemble(np.concatenate([p.nodes for p in parts]),node_offsets,leaf_offsets,
        np.concatenate([p.coefficients for p in parts]),b,np.asarray(bias,dtype=np.float32),
        n_features,task,'dense' if basis is None else 'low_rank')
    rows = np.concatenate([p.rows+int(offset) for p,offset in zip(parts,leaf_offsets[:-1])]).astype(np.int32)
    columns = np.concatenate([p.columns for p in parts])
    values = np.concatenate([p.values for p in parts])
    return ThresholdModel(base,rows,columns,values,np.zeros(len(bias),np.float32) if shifts is None else shifts)
