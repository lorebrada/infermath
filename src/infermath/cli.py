"""Command-line interface: ``infermath <command> ...``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .cost import cost_per_million_tokens
from .hardware import ACCELERATORS, UnsupportedPrecision, get_accelerator
from .kvcache import kv_cache_bytes, max_batch, max_cached_tokens
from .models import MODELS, get_model
from .roofline import critical_batch, decode_step, model_critical_batch, prefill_time


def _gib(n: float) -> str:
    return f"{n / 2**30:,.2f} GiB"


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for k, row in enumerate(rows):
        cells = [
            c.ljust(w) if i == 0 else c.rjust(w)
            for i, (c, w) in enumerate(zip(row, widths, strict=True))
        ]
        lines.append("  ".join(cells).rstrip())
        if k == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def cmd_gpus(_: argparse.Namespace) -> str:
    rows = [["key", "memory", "bandwidth", "bf16 dense", "fp8 dense", "fp4 dense", "B* (bf16)"]]
    for a in ACCELERATORS.values():

        def peak(dtype: str, acc: object = a) -> str:
            v = acc.dense_flops.get(dtype)  # type: ignore[attr-defined]
            return f"{v / 1e12:,.1f} TFLOP/s" if v else "-"

        rows.append(
            [
                a.key,
                f"{a.memory_bytes / 1e9:.0f} GB",
                f"{a.memory_bandwidth / 1e12:.2f} TB/s",
                peak("bf16"),
                peak("fp8"),
                peak("fp4"),
                f"{critical_batch(a, 'bf16'):.1f}",
            ]
        )
    return _table(rows)


def cmd_models(_: argparse.Namespace) -> str:
    rows = [["key", "params", "active", "layers", "attention", "KV per token (bf16)"]]
    for m in MODELS.values():
        if m.mla is not None:
            attention = f"MLA, {m.n_heads} heads"
        else:
            attention = f"{m.n_heads}/{m.n_kv_heads} heads"
        rows.append(
            [
                m.key,
                f"{m.params / 1e9:.2f} B",
                f"{m.active_params / 1e9:.2f} B",
                str(m.n_layers),
                attention,
                f"{m.kv_bytes_per_token('bf16') / 1024:,.1f} KiB",
            ]
        )
    return _table(rows)


def cmd_bstar(args: argparse.Namespace) -> str:
    acc = get_accelerator(args.gpu)
    lines = [f"{acc.name}"]
    for dtype in acc.dense_flops:
        lines.append(f"  {dtype:5} critical batch = {critical_batch(acc, dtype):.1f}")
    if args.model:
        m = get_model(args.model)
        b = model_critical_batch(acc, m, args.dtype)
        lines.append(f"  {m.name}, {args.dtype}: compute-bound from batch {b:,}")
    return "\n".join(lines)


def cmd_kv(args: argparse.Namespace) -> str:
    m = get_model(args.model)
    per_token = m.kv_bytes_per_token(args.dtype)
    total = kv_cache_bytes(m, args.context * args.batch, args.dtype)
    out = [
        f"{m.name}, {args.dtype} KV cache",
        f"  per token:   {per_token:,.0f} bytes",
        f"  {args.batch} x {args.context:,} tokens: {_gib(total)}",
    ]
    if args.gpu:
        acc = get_accelerator(args.gpu)
        w = args.weight_dtype
        tokens = max_cached_tokens(acc, m, tp=args.tp, weight_dtype=w, kv_dtype=args.dtype)
        seqs = max_batch(acc, m, args.context, tp=args.tp, weight_dtype=w, kv_dtype=args.dtype)
        out.append(
            f"  fits on {args.tp} x {acc.key}: {tokens:,} tokens, "
            f"{seqs} sequences of {args.context:,} ({w} weights, 90% of memory)"
        )
    return "\n".join(out)


def cmd_decode(args: argparse.Namespace) -> str:
    acc = get_accelerator(args.gpu)
    m = get_model(args.model)
    step = decode_step(
        acc, m, args.batch, args.context, dtype=args.dtype, kv_dtype=args.kv_dtype, tp=args.tp
    )
    out = [
        f"{m.name} on {args.tp} x {acc.name}, {args.dtype} weights, "
        f"batch {args.batch}, context {args.context:,}",
        f"  compute time  {step.compute_time * 1e3:8.3f} ms",
        f"  memory time   {step.memory_time * 1e3:8.3f} ms"
        f"   (weights {_gib(step.weight_bytes)}, KV {_gib(step.kv_bytes)})",
        f"  step >=       {step.time * 1e3:8.3f} ms, {step.bound}-bound",
        f"  throughput <= {step.tokens_per_second:,.0f} tokens/s"
        f" ({step.per_sequence_tokens_per_second:,.1f} per sequence)",
    ]
    if args.price is not None:
        cost = cost_per_million_tokens(args.price, step.tokens_per_second, devices=args.tp)
        out.append(f"  cost >=       ${cost:,.4f} per million output tokens at ${args.price}/h")
    if args.prompt:
        ttft = prefill_time(acc, m, args.prompt, dtype=args.dtype, tp=args.tp)
        out.append(f"  prefill of {args.prompt:,} tokens >= {ttft * 1e3:.1f} ms")
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="infermath",
        description="Back-of-the-envelope LLM inference math. All times are lower "
        "bounds and all throughputs upper bounds.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("gpus", help="list accelerators").set_defaults(func=cmd_gpus)
    sub.add_parser("models", help="list models").set_defaults(func=cmd_models)

    b = sub.add_parser("bstar", help="critical batch size for each precision")
    b.add_argument("--gpu", required=True, choices=list(ACCELERATORS))
    b.add_argument("--model", choices=list(MODELS), help="also the batch for this model")
    b.add_argument("--dtype", default="bf16")
    b.set_defaults(func=cmd_bstar)

    k = sub.add_parser("kv", help="KV-cache size, and how much fits on a GPU")
    k.add_argument("--model", required=True, choices=list(MODELS))
    k.add_argument("--context", type=int, required=True)
    k.add_argument("--batch", type=int, default=1)
    k.add_argument("--dtype", default="bf16", help="KV-cache precision")
    k.add_argument("--weight-dtype", default="bf16")
    k.add_argument("--gpu", choices=list(ACCELERATORS))
    k.add_argument("--tp", type=int, default=1)
    k.set_defaults(func=cmd_kv)

    d = sub.add_parser("decode", help="roofline bound for one decode step")
    d.add_argument("--gpu", required=True, choices=list(ACCELERATORS))
    d.add_argument("--model", required=True, choices=list(MODELS))
    d.add_argument("--batch", type=int, default=1)
    d.add_argument("--context", type=int, default=0)
    d.add_argument("--dtype", default="bf16")
    d.add_argument("--kv-dtype", default=None)
    d.add_argument("--tp", type=int, default=1)
    d.add_argument("--price", type=float, default=None, help="dollars per device-hour")
    d.add_argument("--prompt", type=int, default=0, help="also bound prefill time for a prompt")
    d.set_defaults(func=cmd_decode)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print(args.func(args))
    except (UnsupportedPrecision, ValueError, KeyError) as e:
        print(f"infermath: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
