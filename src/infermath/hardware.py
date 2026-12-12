"""Accelerator specifications.

Every number used in a calculation is a dense peak. NVIDIA's Hopper datasheets
print tensor-core throughput with 2:4 structured sparsity and state in a
footnote that the dense figure is half of it, so those values are halved here
and the printed figure is kept next to them in ``datasheet_sparse_flops``.
Mixing a sparse peak with a dense one is the easiest way to be off by 2x, which
is why the two never share a field.

Memory capacity is the datasheet number in decimal gigabytes (1 GB = 10^9
bytes). The memory a framework can use is somewhat less.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

GB = 1e9
TB = 1e12
TFLOPS = 1e12

#: Bytes per element for the precisions the models below use.
BYTES_PER_ELEMENT: Mapping[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "fp4": 0.5,
}


class UnsupportedPrecision(ValueError):
    """The accelerator has no tensor-core peak for the requested precision."""


def bytes_per_element(dtype: str) -> float:
    try:
        return BYTES_PER_ELEMENT[dtype]
    except KeyError:
        known = ", ".join(BYTES_PER_ELEMENT)
        raise ValueError(f"unknown precision {dtype!r}; known: {known}") from None


@dataclass(frozen=True)
class Accelerator:
    key: str
    name: str
    #: Datasheet memory capacity in bytes.
    memory_bytes: float
    #: Peak memory bandwidth in bytes per second.
    memory_bandwidth: float
    #: Dense tensor-core peak in FLOP/s, by precision.
    dense_flops: Mapping[str, float]
    #: Where the numbers come from.
    source: str
    #: Peaks as printed with structured sparsity, for reference only.
    datasheet_sparse_flops: Mapping[str, float] = field(default_factory=dict)

    def peak_flops(self, dtype: str) -> float:
        """Dense peak FLOP/s at ``dtype``."""
        try:
            return self.dense_flops[dtype]
        except KeyError:
            have = ", ".join(self.dense_flops)
            raise UnsupportedPrecision(
                f"{self.name} has no {dtype} tensor-core peak (has: {have})"
            ) from None


def _halved(sparse: Mapping[str, float]) -> dict[str, float]:
    return {k: v / 2 for k, v in sparse.items()}


_H100_SPARSE = {"bf16": 1979 * TFLOPS, "fp16": 1979 * TFLOPS, "fp8": 3958 * TFLOPS}
_H200_SPARSE = {"bf16": 1979 * TFLOPS, "fp16": 1979 * TFLOPS, "fp8": 3958 * TFLOPS}

H100_SXM = Accelerator(
    key="h100-sxm",
    name="NVIDIA H100 SXM",
    memory_bytes=80 * GB,
    memory_bandwidth=3.35 * TB,
    dense_flops=_halved(_H100_SPARSE),
    datasheet_sparse_flops=_H100_SPARSE,
    source="https://www.nvidia.com/en-us/data-center/h100/",
)

H200_SXM = Accelerator(
    key="h200-sxm",
    name="NVIDIA H200 SXM",
    memory_bytes=141 * GB,
    memory_bandwidth=4.8 * TB,
    dense_flops=_halved(_H200_SPARSE),
    datasheet_sparse_flops=_H200_SPARSE,
    source="https://www.nvidia.com/en-us/data-center/h200/",
)

A100_SXM_80GB = Accelerator(
    key="a100-sxm-80gb",
    name="NVIDIA A100 80GB SXM",
    memory_bytes=80 * GB,
    memory_bandwidth=2039 * GB,
    dense_flops={"bf16": 312 * TFLOPS, "fp16": 312 * TFLOPS},
    datasheet_sparse_flops={"bf16": 624 * TFLOPS, "fp16": 624 * TFLOPS},
    source="https://www.nvidia.com/en-us/data-center/a100/",
)

MI300X = Accelerator(
    key="mi300x",
    name="AMD Instinct MI300X",
    memory_bytes=192 * GB,
    memory_bandwidth=5.3 * TB,
    dense_flops={"bf16": 1307.4 * TFLOPS, "fp16": 1307.4 * TFLOPS, "fp8": 2614.9 * TFLOPS},
    datasheet_sparse_flops={
        "bf16": 2614.9 * TFLOPS,
        "fp16": 2614.9 * TFLOPS,
        "fp8": 5229.8 * TFLOPS,
    },
    source=(
        "https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/"
        "data-sheets/amd-instinct-mi300x-data-sheet.pdf"
    ),
)

# Blackwell, like Hopper, is printed with sparsity. NVIDIA's own pages give
# board totals for eight GPUs (36 PFLOP/s BF16 sparse for HGX B200, so 2.25 dense
# per GPU); the per-GPU table is from Lenovo's product guide for the same board.
_B200_SPARSE = {
    "bf16": 4500 * TFLOPS,
    "fp16": 4500 * TFLOPS,
    "fp8": 9000 * TFLOPS,
    "fp4": 18000 * TFLOPS,
}

B200 = Accelerator(
    key="b200",
    name="NVIDIA B200 (HGX)",
    memory_bytes=180 * GB,
    memory_bandwidth=7.7 * TB,
    dense_flops=_halved(_B200_SPARSE),
    datasheet_sparse_flops=_B200_SPARSE,
    source="https://lenovopress.lenovo.com/lp2226.pdf",
)

MI355X = Accelerator(
    key="mi355x",
    name="AMD Instinct MI355X",
    memory_bytes=288 * GB,
    memory_bandwidth=8 * TB,
    dense_flops={
        "bf16": 2516.6 * TFLOPS,
        "fp16": 2516.6 * TFLOPS,
        "fp8": 5033.2 * TFLOPS,
        "fp4": 10066.3 * TFLOPS,
    },
    datasheet_sparse_flops={
        "bf16": 5033.2 * TFLOPS,
        "fp16": 5033.2 * TFLOPS,
        "fp8": 10066.4 * TFLOPS,
        "fp4": 20132.6 * TFLOPS,
    },
    source=(
        "https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/"
        "product-briefs/amd-instinct-mi355x-gpu-brochure.pdf"
    ),
)

ACCELERATORS: Mapping[str, Accelerator] = {
    a.key: a for a in (A100_SXM_80GB, H100_SXM, H200_SXM, MI300X, B200, MI355X)
}


def get_accelerator(key: str) -> Accelerator:
    try:
        return ACCELERATORS[key]
    except KeyError:
        known = ", ".join(ACCELERATORS)
        raise KeyError(f"unknown accelerator {key!r}; known: {known}") from None
