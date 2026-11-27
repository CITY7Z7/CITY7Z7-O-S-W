# Changelog

## Unreleased

### Added
- Project scaffolding: `pyproject.toml`, `.gitignore`, `.editorconfig`, pre-commit config, GitHub Actions CI.
- Automated checks: Ruff, Mypy, pytest, and script compilation in CI.
- Unit tests for helper and system monitor logic.
- `ollama_client.py` for Ollama CLI/HTTP helpers and model parsing.
- `system_monitor.py` for metric normalization and typeperf GPU parsing.

### Changed
- Normalized legacy formatting/imports in `OlamaStartWin_v1.5.0.py`.
- Split large GUI builder into smaller section builders.
- Clarified model state naming (`installed_models` vs `loaded_model_names`).
- Replaced remaining Russian UI strings with English.

### Fixed
- Removed dead monitor history/model detail state.
- Added debug logging for previously silent failure paths.
