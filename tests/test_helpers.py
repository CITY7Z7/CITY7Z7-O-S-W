from __future__ import annotations

from ollama_client import format_bytes, parse_ollama_list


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
