# Contributing to ChronoGraph

1. **Branching:** Create or switch to your feature branch (e.g., `Adnan`), commit changes, and merge into `main` once verified.
2. **Testing:** Run `pytest -v` from `chronograph/` and ensure all unit and integration tests pass before pushing.
3. **Evaluation:** Run `python eval/run_eval.py` when modifying retrieval, extraction, or synthesis logic to verify Temporal Precision, Multi-Hop Causal Recall, and Citation Faithfulness.
4. **Code Style:** Keep modules typed with Pydantic/dataclasses and preserve docstrings.
