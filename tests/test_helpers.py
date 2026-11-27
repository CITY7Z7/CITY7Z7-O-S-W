from __future__ import annotations

import ast
from pathlib import Path


def _load_format_bytes():
    script_path = Path(__file__).resolve().parents[1] / "OlamaStartWin_v1.5.0.py"
    source = script_path.read_text(encoding="utf-8")
    module = ast.parse(source, filename=str(script_path))

    func_node = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "format_bytes"
    )
    func_source = ast.get_source_segment(source, func_node)
    namespace: dict[str, object] = {}
    exec(compile(func_source, str(script_path), "exec"), namespace)
    return namespace["format_bytes"]


format_bytes = _load_format_bytes()


def test_format_bytes_formats_units() -> None:
    assert format_bytes(0) == "0.0 B"
    assert format_bytes(1024) == "1.0 KB"
    assert format_bytes(1024 * 1024) == "1.0 MB"


def test_format_bytes_returns_original_string_for_invalid_input() -> None:
    assert format_bytes("n/a") == "n/a"
