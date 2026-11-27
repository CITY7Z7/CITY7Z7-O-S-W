from __future__ import annotations

import ast
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast


def _load_module_functions(*names: str) -> dict[str, object]:
    script_path = Path(__file__).resolve().parents[1] / "OlamaStartWin_v1.5.0.py"
    source = script_path.read_text(encoding="utf-8")
    module = ast.parse(source, filename=str(script_path))

    namespace: dict[str, object] = {"re": re}
    descriptions_node = next(
        node
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "DESCRIPTIONS" for target in node.targets
        )
    )
    descriptions_source = ast.get_source_segment(source, descriptions_node)
    assert descriptions_source is not None
    exec(compile(descriptions_source, str(script_path), "exec"), namespace)

    for name in names:
        func_node = next(
            node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name
        )
        func_source = ast.get_source_segment(source, func_node)
        assert func_source is not None
        exec(compile(func_source, str(script_path), "exec"), namespace)
    return namespace


_funcs = _load_module_functions("format_bytes", "parse_ollama_list")
format_bytes = cast(Callable[[object], str], _funcs["format_bytes"])
parse_ollama_list = cast(Callable[[str], list[dict[str, str]]], _funcs["parse_ollama_list"])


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
