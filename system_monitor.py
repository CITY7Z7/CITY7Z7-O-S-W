from __future__ import annotations

from typing import Any

__all__ = ["clamp_percent", "parse_typeperf_gpu_output", "ram_usage_percent"]


def parse_typeperf_gpu_output(output: str) -> float | None:
    """
    Parse `typeperf` GPU Engine utilization output.

    Returns the busiest GPU engine as a percentage in the 0-100 range,
    or None when no usable counter value is found.
    """

    values: list[float] = []

    for line in output.splitlines():
        if not line or line.startswith('"\\'):
            continue

        # typeperf CSV lines contain a timestamp followed by counters.
        for part in line.split(",")[1:]:
            part = part.strip().strip('"')

            try:
                value = float(part.replace("%", ""))
            except ValueError:
                continue

            if 0 <= value <= 1000:
                values.append(value)

    if not values:
        return None

    return max(0.0, min(100.0, max(values)))


def clamp_percent(value: Any) -> float:
    try:
        number = float(value or 0)
    except Exception:
        number = 0.0
    return max(0.0, min(100.0, number))


def ram_usage_percent(used: Any, total: Any) -> float:
    try:
        used_value = float(used)
        total_value = float(total)
    except Exception:
        return 0.0
    if total_value <= 0:
        return 0.0
    return clamp_percent((used_value / total_value) * 100)
