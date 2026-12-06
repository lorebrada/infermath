"""Turning throughput into price."""

from __future__ import annotations


def cost_per_million_tokens(
    price_per_device_hour: float, tokens_per_second: float, devices: int = 1
) -> float:
    """Dollars per million generated tokens.

    With a throughput from :func:`infermath.roofline.decode_step`, which is an
    upper bound, this is a lower bound on cost: no deployment on that hardware
    at that price can be cheaper.
    """
    if tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be positive")
    dollars_per_second = price_per_device_hour * devices / 3600.0
    return dollars_per_second / tokens_per_second * 1e6
