"""Kaggle Community Benchmarks (kaggle_benchmarks SDK) runner for frontier multimodal models.

Runs inside a Kaggle Notebook environment where `kaggle_benchmarks` is available without API keys.
Inspects `list(kbench.llms.keys())`, evaluates C0 (blind), C1 (visual), and C3 (oracle-state)
with temperature=0, retry/backoff, resume-safe JSONL caching, and outputs responses.jsonl + responses.csv.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


PREFERRED_FRONTIER_SUBSTRINGS = ("gemini", "claude", "deepseek", "qwen", "gemma")


def _select_frontier_models(available: list[str], max_models: int = 2) -> list[str]:
    chosen: list[str] = []
    for sub in PREFERRED_FRONTIER_SUBSTRINGS:
        for name in available:
            if sub in name.lower() and name not in chosen:
                chosen.append(name)
                break
        if len(chosen) >= max_models:
            break
    if not chosen:
        chosen = available[:max_models]
    return chosen


def _load_done(resp_jsonl: Path) -> set[tuple[str, str, str]]:
    if not resp_jsonl.exists():
        return set()
    done: set[tuple[str, str, str]] = set()
    for line in resp_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") == "ok":
            done.add((r["model"], r["task_id"], r.get("condition", "C1")))
    return done


def run_kbench_eval(
    tasks_jsonl: Path,
    bundle_root: Path,
    out_dir: Path,
    max_models: int = 2,
    conditions: tuple[str, ...] = ("C0", "C1", "C3"),
    limit: int | None = None,
) -> None:
    import kaggle_benchmarks as kbench  # type: ignore
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    resp_jsonl = out_dir / "responses.jsonl"
    tasks = [json.loads(l) for l in tasks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit is not None:
        tasks = tasks[:limit]

    available = sorted(list(kbench.llms.keys()))
    print(f"Available kbench LLMs: {available}")
    selected = _select_frontier_models(available, max_models=max_models)
    print(f"Selected frontier models: {selected}")

    done = _load_done(resp_jsonl)

    with open(resp_jsonl, "a", encoding="utf-8") as fout:
        for model_name in selected:
            llm = kbench.llms[model_name]
            for cond in conditions:
                subset = tasks if cond == "C1" else [t for t in tasks if t["variant"] in ("base", "twin")]
                for t in subset:
                    tid = t["task_id"]
                    if (model_name, tid, cond) in done:
                        continue

                    if cond == "C0":
                        prompt_text = "NOTE: No image is attached (text-only blind test).\n" + t["question"]
                        img_obj = None
                    elif cond == "C3":
                        prompt_text = (
                            f"{t['c3_state']}\n\n"
                            "Using strictly the structured P&ID state above, answer:\n" + t["question"]
                        )
                        img_obj = None
                    else:
                        prompt_text = t["question"]
                        img_obj = Image.open(bundle_root / t["image"]).convert("RGB")

                    last_err = ""
                    raw_text = ""
                    status = "error"
                    fin = "error"

                    for attempt in range(3):
                        try:
                            if img_obj is not None:
                                try:
                                    res = llm.prompt(prompt_text, image=img_obj, temperature=0)
                                except TypeError:
                                    res = llm.prompt(prompt_text, image=img_obj)
                            else:
                                try:
                                    res = llm.prompt(prompt_text, temperature=0)
                                except TypeError:
                                    res = llm.prompt(prompt_text)

                            raw_text = res if isinstance(res, str) else getattr(res, "text", str(res))
                            fin = getattr(res, "finish_reason", "stop") or "stop"
                            status = "ok"
                            last_err = ""
                            break
                        except Exception as exc:
                            last_err = f"{type(exc).__name__}: {exc}"
                            time.sleep(2.0 * (attempt + 1))

                    rec = {
                        "model": model_name,
                        "task_id": tid,
                        "condition": cond,
                        "status": status,
                        "response": raw_text,
                        "finish_reason": fin,
                        "error": last_err,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    fout.flush()
                    if status == "ok":
                        done.add((model_name, tid, cond))

    try:
        from eval.report import generate_reports

        generate_reports(tasks_jsonl, resp_jsonl, out_dir)
    except Exception as exc:
        print(f"[INFO] Report generation deferred: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kaggle Benchmarks frontier eval on PipingFlow.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--bundle-root", default=".")
    parser.add_argument("--out", default="results/pilot")
    parser.add_argument("--max-models", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_kbench_eval(
        tasks_jsonl=Path(args.tasks),
        bundle_root=Path(args.bundle_root),
        out_dir=Path(args.out),
        max_models=args.max_models,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
