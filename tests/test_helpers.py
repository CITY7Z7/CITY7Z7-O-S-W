from __future__ import annotations

import sys
from unittest import mock

from ollama_client import (
    OLLAMA_PROCESS_NAMES,
    api_generate,
    build_generation_stats,
    format_bytes,
    is_safe_model_name,
    ollama_api_available,
    ollama_process_running,
    parse_ollama_list,
    parse_progress_percent,
    run_command,
)


def test_format_bytes_formats_units() -> None:
    assert format_bytes(0) == "0.0 B"
    assert format_bytes(1024) == "1.0 KB"
    assert format_bytes(1024 * 1024) == "1.0 MB"


def test_format_bytes_returns_original_string_for_invalid_input() -> None:
    assert format_bytes("n/a") == "n/a"


def test_parse_ollama_list_parses_model_rows() -> None:
    output = """NAME                       ID              SIZE      MODIFIED
qwen2.5:7b                 845dbda0ea48    4.7 GB    2 days ago
gemma2:2b                  8ccf136fdd52    1.6 GB    3 weeks ago
"""

    models = parse_ollama_list(output)

    assert [model["name"] for model in models] == ["qwen2.5:7b", "gemma2:2b"]
    assert models[0]["id"] == "845dbda0ea48"
    assert models[0]["size"] == "4.7 GB"
    assert models[0]["modified"] == "2 days ago"


def test_parse_ollama_list_returns_empty_for_header_only() -> None:
    assert parse_ollama_list("NAME ID SIZE MODIFIED\n") == []


def test_build_generation_stats_calculates_tokens_per_second() -> None:
    stats = build_generation_stats(
        {
            "response": "ok",
            "eval_count": 50,
            "eval_duration": 2_000_000_000,
            "prompt_eval_count": 10,
            "total_duration": 3_000_000_000,
        },
        wall_time=2.5,
    )

    assert stats["response"] == "ok"
    assert stats["eval_count"] == 50
    assert stats["prompt_eval_count"] == 10
    assert stats["wall_time"] == 2.5
    assert stats["eval_seconds"] == 2.0
    assert stats["tokens_per_second"] == 25.0
    assert stats["total_duration"] == 3_000_000_000


def test_build_generation_stats_handles_missing_duration() -> None:
    stats = build_generation_stats({"response": "ok"}, wall_time=1.0)

    assert stats["eval_count"] == 0
    assert stats["eval_seconds"] == 0
    assert stats["tokens_per_second"] == 0


def test_run_command_returns_stdout() -> None:
    code, stdout, stderr = run_command([sys.executable, "-c", "print('ok')"], timeout=10)

    assert code == 0
    assert stdout == "ok"
    assert stderr == ""


def test_run_command_reports_timeout() -> None:
    code, stdout, stderr = run_command(
        [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1
    )

    assert code == -1
    assert stdout == ""
    assert "exceeded" in stderr.lower()


def test_ollama_process_running_detects_ollama() -> None:
    proc = mock.Mock()
    proc.info = {"name": "ollama.exe"}
    with mock.patch("ollama_client.psutil.process_iter", return_value=[proc]):
        assert ollama_process_running() is True


def test_ollama_process_running_returns_false_on_error() -> None:
    with mock.patch("ollama_client.psutil.process_iter", side_effect=RuntimeError("boom")):
        assert ollama_process_running() is False


def test_ollama_api_available_returns_true_on_200() -> None:
    response = mock.MagicMock()
    response.status = 200
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    with mock.patch("ollama_client.urllib.request.urlopen", return_value=response):
        assert ollama_api_available("http://127.0.0.1:11434") is True


def test_ollama_api_available_returns_false_on_error() -> None:
    with mock.patch("ollama_client.urllib.request.urlopen", side_effect=RuntimeError("offline")):
        assert ollama_api_available("http://127.0.0.1:11434") is False


def test_api_generate_returns_result_and_wall_time() -> None:
    response = mock.MagicMock()
    response.read.return_value = (
        b'{"response":"hello","eval_count":2,"eval_duration":1000000000,'
        b'"prompt_eval_count":1,"total_duration":1500000000}'
    )
    response.__enter__.return_value = response
    response.__exit__.return_value = False

    with mock.patch("ollama_client.urllib.request.urlopen", return_value=response):
        result, wall_time = api_generate("qwen2.5:3b", "hi", host="http://127.0.0.1:11434")

    assert result["response"] == "hello"
    assert result["eval_count"] == 2
    assert wall_time >= 0


def test_is_safe_model_name_rejects_cmd_injection() -> None:
    assert is_safe_model_name("qwen2.5:3b") is True
    assert is_safe_model_name("SetneufPT/Qwopus3.5-9B_Q3_64k_8GB-GPU:latest") is True
    assert is_safe_model_name('x" & calc.exe & ') is False
    assert is_safe_model_name("a|b") is False
    assert is_safe_model_name("") is False
    assert is_safe_model_name(None) is False


def test_parse_progress_percent_takes_last_value() -> None:
    assert parse_progress_percent("completed 5/100 5% downloading 200MB 50%") == 50
    assert parse_progress_percent("pulling manifest 100%") == 100
    assert parse_progress_percent("no percent here") is None
    assert parse_progress_percent("") is None


def test_parse_ollama_list_skips_single_space_rows() -> None:
    output = "NAME  ID  SIZE  MODIFIED\nqwen2.5:7b 845dbda0ea48 4.7 GB 2 days ago\n"

    assert parse_ollama_list(output) == []


def test_stop_and_sos_share_process_list() -> None:
    assert "ollama.exe" in OLLAMA_PROCESS_NAMES
    assert "llama-server.exe" in OLLAMA_PROCESS_NAMES
