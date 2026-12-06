"""Unified API runner (Google AI Studio / OpenRouter / Groq / OpenAI-compatible) for local pilot & full evals.

Reads keys strictly from environment variables (or root .env via python-dotenv) without ever hardcoding
or logging secrets. Emits identical responses.jsonl + scored responses.csv as the Kaggle runners.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from eval.report import generate_reports


def _find_env_file(start: Path) -> Path | None:
    for parent in [start] + list(start.parents):
        cand = parent / ".env"
        if cand.exists():
            return cand
    return None


def _encode_image_b64(img_path: Path, max_size: tuple[int, int] | None = None) -> str:
    if max_size is None:
        return base64.b64encode(img_path.read_bytes()).decode("ascii")
    import io
    from PIL import Image
    im = Image.open(img_path).convert("RGB").resize(max_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _prompt_for_condition(task: dict[str, Any], cond: str) -> str:
    if cond == "C0":
        return (
            "NOTE: No image is attached (text-only blind test). "
            "Provide your best guess without the diagram and end strictly with: FINAL ANSWER: <value>\n"
            + task["question"]
        )
    if cond == "C3":
        return (
            f"{task['c3_state']}\n\n"
            "Using strictly the structured P&ID connectivity and valve states listed above, answer:\n"
            + task["question"]
        )
    return task["question"]


def _norm_finish_reason(raw_fr: str) -> str:
    up = raw_fr.upper()
    if "STOP" in up:
        return "stop"
    if "MAX_TOKENS" in up or "LENGTH" in up:
        return "max_tokens"
    return raw_fr.lower()


def _call_google_genai(
    api_key: str,
    model_name: str,
    prompt_text: str,
    img_path: Path | None,
    thinking_budget: int | None = 512,
    lowres: bool = False,
) -> tuple[str, str]:
    from google import genai
    from google.genai import types
    from PIL import Image

    client = genai.Client(api_key=api_key, http_options={"timeout": 60000})
    contents: list[Any] = []
    if img_path is not None:
        im = Image.open(img_path).convert("RGB")
        if lowres:
            im = im.resize((768, 576), Image.Resampling.LANCZOS)
        contents.append(im)
    contents.append(prompt_text)

    cfg_kw: dict[str, Any] = {"temperature": 0.0, "max_output_tokens": 4096}
    if thinking_budget is not None and ("gemini-2.5" in model_name or "gemini-3" in model_name):
        cfg_kw["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    cfg = types.GenerateContentConfig(**cfg_kw)
    resp = client.models.generate_content(model=model_name, contents=contents, config=cfg)
    text = getattr(resp, "text", None) or ""
    fin = "stop"
    try:
        if resp.candidates:
            fin = _norm_finish_reason(str(resp.candidates[0].finish_reason))
    except Exception:
        pass
    return text.strip(), fin


def _call_openai_compat(
    base_url: str,
    api_key: str,
    model_name: str,
    prompt_text: str,
    img_path: Path | None,
    disable_reasoning: bool = False,
    lowres: bool = False,
) -> tuple[str, str]:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
    content: list[dict[str, Any]] = []
    if img_path is not None:
        b64 = _encode_image_b64(img_path, max_size=(768, 576) if lowres else None)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            }
        )
    content.append({"type": "text", "text": prompt_text})

    extra_body = {"reasoning": {"enabled": False}} if disable_reasoning else None
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}],
        temperature=0.0,
        max_tokens=2048,
        extra_body=extra_body,
    )
    msg = resp.choices[0].message.content or ""
    fin = _norm_finish_reason(str(resp.choices[0].finish_reason or "stop"))
    return msg.strip(), fin


def run_api_eval(
    tasks_jsonl: Path,
    bundle_root: Path,
    out_dir: Path,
    provider: str,
    model_name: str,
    conditions: tuple[str, ...] = ("C0", "C1", "C3"),
    limit: int | None = None,
    sleep_sec: float = 1.5,
    thinking_budget: int | None = 512,
    disable_reasoning: bool = False,
) -> dict[str, Any]:
    env_p = _find_env_file(Path.cwd())
    if env_p is not None:
        load_dotenv(env_p, override=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    resp_jsonl = out_dir / "responses.jsonl"

    done: set[tuple[str, str, str]] = set()
    if resp_jsonl.exists():
        for line in resp_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add((r["model"], r["task_id"], r["condition"]))

    tasks = [json.loads(l) for l in tasks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit is not None:
        tasks = tasks[:limit]

    if provider == "google":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("google_LLM_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Missing google_LLM_API_KEY / GEMINI_API_KEY in environment")
        base_url = ""
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("open_router_LLM_API_KEY")
        if not api_key:
            raise RuntimeError("Missing open_router_LLM_API_KEY / OPENROUTER_API_KEY in environment")
        base_url = "https://openrouter.ai/api/v1"
    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_LLM_API_KEY") or os.getenv("Groq_LLM_API_KEY")
        if not api_key:
            raise RuntimeError("Missing groq_LLM_API_KEY / GROQ_API_KEY in environment")
        base_url = "https://api.groq.com/openai/v1"
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    model_label = f"{provider}:{model_name}"
    with open(resp_jsonl, "a", encoding="utf-8") as fout:
        for cond in conditions:
            if cond == "C1":
                subset = tasks
            elif cond in ("C1_lowres", "C1_highres"):
                subset = [t for t in tasks if t["variant"] == "base"]
            else:
                subset = [t for t in tasks if t["variant"] in ("base", "twin")]
            for t in subset:
                tid = t["task_id"]
                if (model_label, tid, cond) in done:
                    continue
                prompt_txt = _prompt_for_condition(t, cond)
                is_img_cond = cond in ("C1", "C1_lowres", "C1_highres")
                img_p = (bundle_root / t["image"]) if is_img_cond else None
                is_lowres = (cond == "C1_lowres")

                raw_text = ""
                fin = "error"
                status = "error"
                err_msg = ""

                for attempt in range(3):
                    try:
                        if provider == "google":
                            raw_text, fin = _call_google_genai(
                                api_key, model_name, prompt_txt, img_p, thinking_budget=thinking_budget, lowres=is_lowres
                            )
                        else:
                            raw_text, fin = _call_openai_compat(
                                base_url, api_key, model_name, prompt_txt, img_p, disable_reasoning=disable_reasoning, lowres=is_lowres
                            )
                        status = "ok"
                        err_msg = ""
                        break
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        time.sleep(3.0 * (attempt + 1))

                rec = {
                    "model": model_label,
                    "task_id": tid,
                    "condition": cond,
                    "status": status,
                    "response": raw_text,
                    "finish_reason": fin,
                    "error": err_msg,
                }
                fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                fout.flush()
                if status == "ok":
                    done.add((model_label, tid, cond))
                time.sleep(sleep_sec)

    return generate_reports(tasks_jsonl, resp_jsonl, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal API evaluation on PipingFlow.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--bundle-root", default=".")
    parser.add_argument("--out", required=True)
    parser.add_argument("--provider", choices=["google", "openrouter", "groq"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--conditions", default="C0,C1,C3")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=1.5)
    parser.add_argument("--thinking-budget", type=int, default=512)
    parser.add_argument("--disable-reasoning", action="store_true")
    args = parser.parse_args()
    conds = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    tb = None if args.thinking_budget < 0 else args.thinking_budget
    summary = run_api_eval(
        tasks_jsonl=Path(args.tasks),
        bundle_root=Path(args.bundle_root),
        out_dir=Path(args.out),
        provider=args.provider,
        model_name=args.model,
        conditions=conds,
        limit=args.limit,
        sleep_sec=args.sleep,
        thinking_budget=tb,
        disable_reasoning=args.disable_reasoning,
    )
    print(json.dumps(summary["causal_by_model"], indent=2))


if __name__ == "__main__":
    main()
