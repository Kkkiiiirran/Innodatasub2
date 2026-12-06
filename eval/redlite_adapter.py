"""Innodata redlite evaluation adapter for PipingFlow (works standalone or with redlite installed)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.report import load_tasks_and_responses


def export_redlite_bundle(
    tasks_jsonl: str | Path,
    responses_jsonl: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Export PipingFlow dataset + scored model runs in Innodata redlite-compatible JSONL format."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tasks, scored = load_tasks_and_responses(tasks_jsonl, responses_jsonl)

    dataset_rows = [
        {
            "id": t["task_id"],
            "input": {"question": t["question"], "image": t["image"], "tier": t["tier"], "skill": t["skill"]},
            "expected": t["ref_answer"],
            "meta": {"twin_group": t["twin_group"], "variant": t["variant"], "answer_type": t["answer_type"]},
        }
        for t in tasks
    ]
    (out_p / "redlite_dataset.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in dataset_rows) + ("\n" if dataset_rows else ""),
        encoding="utf-8",
    )

    run_rows = [
        {
            "id": r["task_id"],
            "model": f"{r['model']}::{r['condition']}",
            "output": r["response"],
            "parsed": r["parsed"],
            "score": 1.0 if r["correct"] else 0.0,
            "error_type": r["error_type"],
            "finish_reason": r["finish_reason"],
        }
        for r in scored
    ]
    (out_p / "redlite_runs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in run_rows) + ("\n" if run_rows else ""),
        encoding="utf-8",
    )

    has_redlite = False
    try:
        import redlite  # type: ignore  # noqa: F401
        has_redlite = True
    except ImportError:
        has_redlite = False

    return {
        "redlite_installed": has_redlite,
        "dataset_records": len(dataset_rows),
        "run_records": len(run_rows),
        "out_dir": str(out_p),
    }
