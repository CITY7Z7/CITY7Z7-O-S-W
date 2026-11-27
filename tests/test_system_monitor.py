from __future__ import annotations

from system_monitor import clamp_percent, parse_typeperf_gpu_output, ram_usage_percent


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


def test_clamp_percent_handles_bounds_and_invalid_values() -> None:
    assert clamp_percent(-5) == 0.0
    assert clamp_percent(42.2) == 42.2
    assert clamp_percent(150) == 100.0
    assert clamp_percent(None) == 0.0
    assert clamp_percent("bad") == 0.0


def test_ram_usage_percent_handles_normal_and_invalid_input() -> None:
    assert ram_usage_percent(512, 1024) == 50.0
    assert ram_usage_percent(0, 0) == 0.0
    assert ram_usage_percent("bad", 1024) == 0.0
