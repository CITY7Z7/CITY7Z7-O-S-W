from __future__ import annotations

from system_monitor import parse_typeperf_gpu_output


def test_parse_typeperf_gpu_output_returns_busiest_engine() -> None:
    output = (
        '"(PDH-CSV 4.0)","\\\\PC\\\\GPU Engine(*)\\\\Utilization Percentage"\n'
        '"02/20/2026 10:00:00.000","0.000000","12.500000","3.000000"\n'
    )

    assert parse_typeperf_gpu_output(output) == 12.5


def test_parse_typeperf_gpu_output_clamps_to_100() -> None:
    output = (
        '"(PDH-CSV 4.0)","\\\\PC\\\\GPU Engine(*)\\\\Utilization Percentage"\n'
        '"02/20/2026 10:00:00.000","150.000000","99.000000"\n'
    )

    assert parse_typeperf_gpu_output(output) == 100.0


def test_parse_typeperf_gpu_output_returns_none_for_no_data() -> None:
    assert parse_typeperf_gpu_output("") is None
    assert parse_typeperf_gpu_output('"header"\n"02/20/2026"," "\n') is None
