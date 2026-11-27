from __future__ import annotations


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
