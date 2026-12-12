from infermath.cli import main


def run(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_gpus(capsys):
    code, out, _ = run(capsys, "gpus")
    assert code == 0
    assert "h100-sxm" in out and "295.4" in out


def test_models(capsys):
    code, out, _ = run(capsys, "models")
    assert code == 0
    assert "llama-3.1-70b" in out and "70.55 B" in out and "320.0 KiB" in out
    assert "deepseek-v3" in out and "37.55 B" in out and "MLA, 128 heads" in out


def test_bstar(capsys):
    code, out, _ = run(capsys, "bstar", "--gpu", "mi300x")
    assert code == 0
    assert "bf16  critical batch = 246.7" in out


def test_bstar_for_a_mixture_of_experts(capsys):
    args = ["bstar", "--gpu", "h200-sxm", "--model", "mixtral-8x7b", "--dtype", "fp8"]
    code, out, _ = run(capsys, *args)
    assert code == 0
    assert "compute-bound from batch 754" in out


def test_kv(capsys):
    code, out, _ = run(
        capsys,
        "kv",
        "--model",
        "llama-3.1-70b",
        "--context",
        "32768",
        "--gpu",
        "h100-sxm",
        "--tp",
        "4",
    )
    assert code == 0
    assert "10.00 GiB" in out
    assert "fits on 4 x h100-sxm" in out


def test_decode(capsys):
    code, out, _ = run(
        capsys,
        "decode",
        "--gpu",
        "h100-sxm",
        "--model",
        "llama-3.1-8b",
        "--batch",
        "1",
        "--price",
        "2.5",
        "--prompt",
        "1000",
    )
    assert code == 0
    assert "memory-bound" in out
    assert "per million output tokens" in out
    assert "prefill of 1,000 tokens" in out


def test_errors_go_to_stderr(capsys):
    code, _, err = run(
        capsys, "decode", "--gpu", "a100-sxm-80gb", "--model", "llama-3.1-8b", "--dtype", "fp8"
    )
    assert code == 1
    assert "no fp8" in err
