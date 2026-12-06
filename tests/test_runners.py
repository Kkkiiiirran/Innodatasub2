"""Unit tests for Kaggle runner helpers and API prompt builders."""

from __future__ import annotations

from notebooks.kaggle_frontier_benchmark import _select_frontier_models
from notebooks.kaggle_open_models import OPEN_MODEL_SPECS, _build_prompt


def test_frontier_model_selection() -> None:
    avail = ["openai/gpt-4", "anthropic/claude-opus-4-6", "google/gemini-3-flash-preview", "deepseek/deepseek-v3.2"]
    chosen = _select_frontier_models(avail, max_models=2)
    assert len(chosen) == 2
    assert any("gemini" in m for m in chosen)
    assert any("claude" in m for m in chosen)


def test_open_model_specs_and_prompt_builder() -> None:
    assert len(OPEN_MODEL_SPECS) == 3
    task = {"question": "Trace S-1.", "c3_state": "STRUCTURED P&ID STATE\nS-1 -> T-1"}
    assert "text-only blind" in _build_prompt(task, "C0").lower()
    assert _build_prompt(task, "C1") == "Trace S-1."
    assert "STRUCTURED P&ID STATE" in _build_prompt(task, "C3")
