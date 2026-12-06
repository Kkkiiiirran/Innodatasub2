"""Advisory visual ambiguity & legibility review + hand-check sheet generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def review_tasks(tasks_jsonl: str | Path, out_md: str | Path | None = None) -> dict[str, Any]:
    """Perform deterministic advisory review of task legibility, crossing density, and human-check sheet."""
    tasks_path = Path(tasks_jsonl)
    records = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    flags: list[dict[str, Any]] = []
    hand_lines = [
        "# PipingFlow Human Visual Audit Sheet",
        "",
        "Inspect each generated P&ID image visually against the reference answer and planted decoy.",
        "This audit is strictly observational; never overwrite deterministic reference answers with model guesses.",
        "",
    ]

    for rec in records:
        tid = rec["task_id"]
        data_path = Path(rec["data_path"])
        if not data_path.is_absolute():
            data_path = tasks_path.parent.parent / data_path
            if not data_path.exists():
                data_path = Path(rec["data_path"])
        scene_d = json.loads(data_path.read_text(encoding="utf-8")) if data_path.exists() else {}

        n_cross = len(scene_d.get("crossings", []))
        n_valves = len(scene_d.get("valves", []))
        n_checks = len(scene_d.get("checks", []))
        item_flags: list[str] = []

        if n_cross >= 12 and rec.get("tier") == 1:
            item_flags.append("high_crossing_count_for_tier1")
        if rec.get("skill") == "valve_isolation_min" and len(str(rec.get("ref_answer", "")).split(",")) >= 3:
            item_flags.append("multi_valve_cut_check_readability")
        if rec.get("variant") == "nuisance_jpeg":
            item_flags.append("check_jpeg_symbol_crispness")

        if item_flags:
            flags.append({"task_id": tid, "flags": item_flags, "crossings": n_cross, "valves": n_valves})

        if rec.get("variant") in ("base", "twin") and len(hand_lines) < 90:
            hand_lines.extend(
                [
                    f"## `{tid}` (Tier {rec['tier']} | `{rec['skill']}` | {rec['variant']})",
                    f"- **Image:** `{rec['image']}` (crossings={n_cross}, valves={n_valves}, checks={n_checks})",
                    f"- **Question:** {rec['question']}",
                    f"- **Gold Reference Answer:** `{rec['ref_answer']}`",
                    f"- **Planted Decoys:** `{rec.get('decoy_answers', [])}`",
                    f"- **Advisory Flags:** `{item_flags or ['none']}`",
                    "- [ ] Visually confirmed legible with unique answer",
                    "",
                ]
            )

    summary = {
        "tasks_reviewed": len(records),
        "flagged_count": len(flags),
        "flags": flags[:25],
    }
    if out_md is not None:
        out_p = Path(out_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(hand_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run advisory review and emit hand-check sheet.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out-md", default="evidence/hand_check.md")
    args = parser.parse_args()
    rep = review_tasks(args.tasks, args.out_md)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
