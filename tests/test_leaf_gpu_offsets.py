"""Check actual CUDA index expressions without allocating the indexed buffers."""
import re

import numpy as np
import pytest

from experiments import accumulated_leaf_gpu, fused_leaf_gpu, prepared_leaf_gpu, unified_leaf_gpu
from experiments import traversal_leaf_gpu as traversal


MODULES = [prepared_leaf_gpu, fused_leaf_gpu, accumulated_leaf_gpu, unified_leaf_gpu]


@pytest.mark.parametrize("module", MODULES)
def test_all_generated_kernels_use_wide_object_offsets(module):
    kernels = module.SOURCE.split('extern "C" __global__ void ')[1:]
    assert len(kernels) == (2 if module in (fused_leaf_gpu, accumulated_leaf_gpu) else 1)
    for kernel in kernels:
        assert "long long obj = blockIdx.x;" in kernel


@pytest.mark.parametrize("module", MODULES)
def test_row_offsets_at_int32_boundary(module):
    cp = pytest.importorskip("cupy")
    # Keep the kernel's object type and actual subscript expressions. Replace the
    # grid coordinate with a scalar input so only two tiny arrays are needed.
    for kernel in module.SOURCE.split('extern "C" __global__ void ')[1:]:
        obj_type = re.search(r"(int|long long) obj = blockIdx.x", kernel).group(1)
        offsets = sorted(set(re.findall(r"\[(obj\*\w+\+[^\]]+)\]", kernel)))
        assert offsets
        stores = "\n".join(f"result[{i}] = {expr};" for i, expr in enumerate(offsets))
        source = f"""
        extern "C" __global__ void probe(int row, int stride, long long* result) {{
            {obj_type} obj = row;
            int k = 0, f = 1, d = stride, width = stride, outputs = stride;
            int latent_stride = stride, OUTPUTS = stride;
            {stores}
        }}
        """
        probe = cp.RawKernel(source, "probe")
        result = cp.empty(len(offsets), cp.int64)
        for stride in (16384, 1024):
            for row in (2**31 // stride - 1, 2**31 // stride, 2**31 // stride + 1):
                probe((1,), (1,), (np.int32(row), np.int32(stride), result))
                np.testing.assert_array_equal(result.get(), [row * stride] * len(offsets), err_msg=str(offsets))


def test_sparse_lanes_and_traversal_tiles_widen_before_arithmetic():
    # ptr values fit int32 but the last inactive lane and the loop increment may not.
    for source in (fused_leaf_gpu.SOURCE, accumulated_leaf_gpu.SOURCE, unified_leaf_gpu.SOURCE,
                   traversal.WARP, traversal.GROUPS, traversal.TILED):
        assert "long long s=(long long)ptr[leaf]+" in source
    assert "long long k=(long long)blockIdx.x*blockDim.x" in traversal.ROUTE
    assert "k<(long long)n*trees" in traversal.ROUTE
    assert "leaves[(long long)t*n+obj]" in traversal.TILED
    assert "(long long)trees*group/4" in traversal.GROUPS
    assert "(long long)trees*(group+1)/4" in traversal.GROUPS


@pytest.mark.parametrize("rows", [131073, 2**31 - 1, 2**31])
def test_row_count_must_fit_kernel_argument(rows):
    check = prepared_leaf_gpu.PreparedLeafGpu._check_rows
    if rows < 2**31:
        check(rows)
    else:
        with pytest.raises(ValueError, match="row count"):
            check(rows)
