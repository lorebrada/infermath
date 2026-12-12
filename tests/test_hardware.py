import pytest

from infermath.hardware import (
    ACCELERATORS,
    B200,
    H100_SXM,
    MI300X,
    MI355X,
    UnsupportedPrecision,
    bytes_per_element,
    get_accelerator,
)


def test_dense_peaks_are_half_the_sparse_datasheet_figures():
    # Exact for NVIDIA, where dense is derived. AMD prints both, rounded to
    # 0.1 TFLOP/s, so 2 x 1307.4 = 2614.8 sits next to a printed 2614.9.
    for acc in ACCELERATORS.values():
        for dtype, sparse in acc.datasheet_sparse_flops.items():
            assert acc.dense_flops[dtype] == pytest.approx(sparse / 2, rel=1e-4)


def test_datasheet_values():
    assert H100_SXM.peak_flops("bf16") == pytest.approx(989.5e12)
    assert H100_SXM.peak_flops("fp8") == pytest.approx(1979e12)
    assert H100_SXM.memory_bandwidth == pytest.approx(3.35e12)
    assert MI300X.peak_flops("bf16") == pytest.approx(1307.4e12)
    assert MI300X.memory_bytes == pytest.approx(192e9)
    assert B200.peak_flops("fp4") == pytest.approx(9000e12)
    assert B200.memory_bandwidth == pytest.approx(7.7e12)
    assert MI355X.peak_flops("bf16") == pytest.approx(2516.6e12)
    assert MI355X.memory_bytes == pytest.approx(288e9)


def test_every_accelerator_has_bf16_and_a_source():
    for acc in ACCELERATORS.values():
        assert acc.peak_flops("bf16") > 0
        assert acc.source.startswith("https://")
        assert set(acc.dense_flops) <= set(acc.datasheet_sparse_flops)


def test_missing_precision_is_an_error():
    with pytest.raises(UnsupportedPrecision):
        get_accelerator("a100-sxm-80gb").peak_flops("fp8")


def test_unknown_names():
    with pytest.raises(KeyError, match="known"):
        get_accelerator("tpu")
    with pytest.raises(ValueError, match="known"):
        bytes_per_element("fp12")
