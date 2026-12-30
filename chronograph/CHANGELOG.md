# Changelog

## [1.2.0] - 2026-12-22
### Changed
- Upgraded Streamlit dashboard (`app.py`) with Apple Liquid Glass frosted blur, animated ambient gradient, dark-navy hero banner, top KPI strip, and interactive incident chain bar.
- Added `.streamlit/config.toml` to enforce high-contrast light-mode rendering regardless of OS/browser dark mode.

## [1.1.0] - 2026-12-21
### Added
- `--json` output flag for `cli.py ask` and `cli.py path` for machine-readable forensic scripting.
- `compare` subcommand in `cli.py` for side-by-side Baseline Vector RAG vs. ChronoGraph evaluation.
- `verify_integrity()` and `get_entity_dossier()` in `src/graph_store.py`, plus `ingest` and `verify` CLI commands.
- Markdown and JSON forensic report export (`export_forensic_markdown`) in `src/synthesizer.py` and `app.py`.
- Expanded unit test suite to 31 passing tests across temporal logic, retrieval, graph integrity, and CLI workflows.

## [1.0.0] - 2026-12-13
### Added
- Initial ChronoGraph: Temporal GraphRAG MVP (`src/`, `app.py`, `eval/`, `tests/`).
- 24-document synthetic enterprise breach dataset (*Operation Midnight Vault*) and 20-question evaluation benchmark.
