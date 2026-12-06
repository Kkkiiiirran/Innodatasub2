"""Label-free metamorphic invariance evaluator for arbitrary P&ID images (PlanProof-inspired)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from eval.scoring import extract_final_answer, normalize_answer


def apply_truth_preserving_transforms(img_path: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """Generate truth-preserving metamorphic copies (border padding, JPEG 75, horizontal margin flip-safe pad)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    src = Image.open(img_path).convert("RGB")
    stem = Path(img_path).stem

    # 1. Clean reference copy
    p_orig = out_p / f"{stem}_orig.png"
    src.save(p_orig, format="PNG")

    # 2. White border padding (48px)
    p_border = out_p / f"{stem}_pad48.png"
    ImageOps.expand(src, border=48, fill=(255, 255, 255)).save(p_border, format="PNG")

    # 3. JPEG quality 75 re-encode
    p_jpeg = out_p / f"{stem}_jpeg75.png"
    jbuf = io.BytesIO()
    src.save(jbuf, format="JPEG", quality=75)
    jbuf.seek(0)
    Image.open(jbuf).convert("RGB").save(p_jpeg, format="PNG")

    # 4. Asymmetric padding (top/left shift)
    p_shift = out_p / f"{stem}_shift.png"
    canvas = Image.new("RGB", (src.width + 64, src.height + 32), (255, 255, 255))
    canvas.paste(src, (48, 24))
    canvas.save(p_shift, format="PNG")

    return {
        "orig": p_orig,
        "pad48": p_border,
        "jpeg75": p_jpeg,
        "shift": p_shift,
    }


def check_label_free_invariance(
    img_path: str | Path,
    question: str,
    answer_type: str,
    infer_fn: Callable[[str, Path], str],
    work_dir: str | Path,
) -> dict[str, object]:
    """Run an image+question through infer_fn across metamorphic copies without needing gold labels.

    Any disagreement across truth-preserving transforms proves at least one model prediction is wrong.
    """
    variants = apply_truth_preserving_transforms(img_path, work_dir)
    preds: dict[str, str | None] = {}
    for name, vpath in variants.items():
        raw = infer_fn(question, vpath)
        cand, _ = extract_final_answer(raw)
        preds[name] = normalize_answer(cand, answer_type)

    unique_vals = set(preds.values())
    consistent = (len(unique_vals) == 1) and (None not in unique_vals)
    return {
        "image": str(img_path),
        "predictions": preds,
        "invariant": consistent,
        "provably_erroneous": not consistent,
    }


def main() -> None:
    import argparse
    import json
    import os
    import tempfile
    from dotenv import load_dotenv
    from eval.api_eval import _call_google_genai, _find_env_file

    parser = argparse.ArgumentParser(description="Run label-free metamorphic invariance audit on PipingFlow.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--bundle-root", default=".")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--out", default="evidence/label_free_invariance.json")
    args = parser.parse_args()

    env_p = _find_env_file(Path.cwd())
    if env_p is not None:
        load_dotenv(env_p, override=False)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("google_LLM_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing google_LLM_API_KEY / GEMINI_API_KEY")

    tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    bases = [t for t in tasks if t["variant"] == "base"][: args.limit]
    root = Path(args.bundle_root)

    def infer_fn(q: str, vp: Path) -> str:
        txt, _ = _call_google_genai(api_key, args.model, q, vp, thinking_budget=512)
        return txt

    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as td:
        for t in bases:
            res = check_label_free_invariance(root / t["image"], t["question"], t["answer_type"], infer_fn, Path(td) / t["task_id"])
            res["task_id"] = t["task_id"]
            res["skill"] = t["skill"]
            results.append(res)

    out_obj = {
        "model": f"google:{args.model}",
        "tasks_tested": len(results),
        "invariant_count": sum(1 for r in results if r["invariant"]),
        "provably_erroneous_count": sum(1 for r in results if r["provably_erroneous"]),
        "invariance_rate": round(sum(1 for r in results if r["invariant"]) / max(1, len(results)), 4),
        "records": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
