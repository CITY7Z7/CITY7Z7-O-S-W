# Changelog

## 1.6.0 — 2026-12-13 — "Machine room" interface redesign, phase 1

Timeline:

1. Reconnaissance — audited the single-file GUI in `CITY7Z7-O-S-W.py`
   (builders, system monitor, status loop) and confirmed a clean tree
   on `main` (UTF-8 without BOM, LF line endings) before touching UI.
2. Design concept — approved the "machine room" mockup (warm graphite
   surfaces, one amber accent; kept outside the repository).
3. Phase 1 implementation — applied the approved look to
   `CITY7Z7-O-S-W.py` only; workers, event queue, confirm dialogs and
   API/CLI calls unchanged.
4. Test gates — `py_compile` clean; Ruff check: "All checks passed!";
   Ruff format initially reformatted 1 file (phase-1 lines plus two
   pre-existing lines), recheck: "1 file already formatted"; pytest:
   22 test functions, exit code 0 (stdout suppressed by the heavy-job
   runner); mypy: "Success: no issues found in 4 source files"
   (the main GUI file is outside the mypy file list, as configured).
   The first GUI smoke run caught a real bug — `STOP`/`SOS` buttons
   raised `TypeError` from duplicated `fg_color` kwargs — which was
   fixed; the re-run GUI smoke lived 6 seconds with empty stderr.
5. EXE build — PyInstaller 6.22.1 was already installed; built
   locally to `dist/CITY7Z7-O-S-W.exe` (31,876,142 bytes). The EXE is
   git-ignored and is not committed. Its smoke run also lived
   6 seconds before being stopped.

### Changed

- New UI token constants in `CITY7Z7-O-S-W.py`: `BG` #191D21,
  `PANEL` #22282E, `INSET` #14181C, `BORDER` #343D45, `TEXT` #E8ECEF,
  `TEXT2` #9AA7B2, `ACCENT` #E8A33D, `LIVE` #4CC38A, `DANGER` #E5534B,
  plus a `font(size, weight, mono)` helper (Segoe UI, Consolas for
  model names, sizes, meter digits and statistics).
- Window is now 1080x820 (minimum 960x640) with a 56px top bar, a
  bordered status pill (dot + text, ●/○ glyphs) and 228px left rail.
- `START` and `TEST` are the only solid amber buttons; `STOP`, `SOS`
  and `Delete from disk` are outline-danger buttons.
- CPU/RAM/GPU meters show large mono percentages on inset cards with
  amber bars; selected-model buttons are ordered CMD, Unload, Info,
  then Delete at the right edge.
- Ignored stray root-level `*.exe` builds and `*.log` files in
  `.gitignore`.

### Not in phase 1

- Custom dialogs replacing `messagebox`, selected-row highlight and
  the `LOADED` badge (planned for phase 2), JSON theme files and
  icon glyphs in buttons.

## Unreleased

### Added
- Project scaffolding: `pyproject.toml`, `.gitignore`, `.editorconfig`.
- Automated checks: Ruff, Mypy, pytest, and script compilation (run locally).
- Unit tests for helper and system monitor logic.
- `ollama_client.py` for Ollama CLI/HTTP helpers and model parsing.
- `system_monitor.py` for metric normalization and typeperf GPU parsing.

### Changed
- Normalized legacy formatting/imports in `CITY7Z7-O-S-W.py`.
- Split large GUI builder into smaller section builders.
- Clarified model state naming (`installed_models` vs `loaded_model_names`).
- Replaced remaining Russian UI strings with English.

### Fixed
- Removed dead monitor history/model detail state.
- Added debug logging for previously silent failure paths.
