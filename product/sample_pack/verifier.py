"""Zero-dependency standalone RL reward verifier for PipingFlow tasks."""

from __future__ import annotations

import re
from typing import Any

HEDGE_RE = re.compile(
    r"\b(?:or|either|maybe|approximately|approx|around|between|possibly)\b",
    re.IGNORECASE,
)


def extract_final_answer(raw_text: str) -> str | None:
    if not raw_text or not raw_text.strip():
        return None
    matches = re.findall(r"FINAL\s+ANSWER\s*:\s*(.+)", raw_text, flags=re.IGNORECASE)
    if matches:
        cand = matches[-1].strip().strip("`*_\"' ")
        return re.sub(r"[.\s]+$", "", cand)
    boxed = re.findall(r"\\boxed\{([^}]+)\}", raw_text)
    if boxed:
        return boxed[-1].strip()
    return None


def normalize_answer(raw_cand: str | None, answer_type: str) -> str | None:
    if raw_cand is None:
        return None
    s = raw_cand.strip()
    if not s or HEDGE_RE.search(s) or "/" in s:
        return None
    s = re.sub(r"\s*(?:LPM|L/min|liters?\s*per\s*minute)\b", "", s, flags=re.IGNORECASE).strip()

    if answer_type == "yes_no":
        up = s.upper().strip(".")
        return "YES" if up in ("YES", "TRUE") else ("NO" if up in ("NO", "FALSE") else None)
    if answer_type == "integer":
        if re.fullmatch(r"[+-]?\d+", s):
            return str(int(s))
        return None
    if answer_type == "set":
        up = s.upper().strip(".")
        if up in ("NONE", "NO TANKS", "NO_TANKS", "EMPTY", "0", "ALREADY_ISOLATED", "ALREADY ISOLATED"):
            return "ALREADY_ISOLATED" if "ALREADY" in up else "NONE"
        tokens = [t.strip(" []()") for t in re.split(r"[,;]+", up) if t.strip(" []()")]
        if not tokens:
            return None
        normed = []
        for tok in tokens:
            m_v = re.fullmatch(r"V-?0*(\d+)", tok)
            m_t = re.fullmatch(r"T-?0*(\d+)", tok)
            if m_v:
                normed.append(f"V-{int(m_v.group(1)):02d}")
            elif m_t:
                normed.append(f"T-{int(m_t.group(1))}")
            else:
                normed.append(tok)
        return ", ".join(sorted(set(normed)))
    if answer_type == "mcq":
        up = s.upper().strip(". []()")
        if up in ("NONE", "NO VALVE", "NO SINGLE VALVE"):
            return "NONE"
        m_v = re.fullmatch(r"V-?0*(\d+)", up)
        return f"V-{int(m_v.group(1)):02d}" if m_v else up
    return s.upper()


def reward(env: dict[str, Any], output: str, shaped: bool = False) -> float:
    """Compute scalar RL reward in [0.0, 1.0].

    When shaped=True, awards 0.5 only for near-misses while pinning planted decoy traps strictly at 0.0.
    """
    spec = env.get("reward_spec", env)
    answer_type = spec["answer_type"]
    gold = normalize_answer(str(spec["ref_answer"]), answer_type) or str(spec["ref_answer"])
    parsed = normalize_answer(extract_final_answer(output), answer_type)
    if parsed is None:
        return 0.0
    if parsed == gold:
        return 1.0
    if not shaped:
        return 0.0

    decoys = {
        normalize_answer(str(d), answer_type) or str(d)
        for d in spec.get("decoy_answers", [])
    }
    if parsed in decoys:
        return 0.0

    if answer_type == "integer":
        try:
            diff = abs(int(parsed) - int(gold))
            if diff <= max(12, int(0.15 * max(1, abs(int(gold))))):
                return 0.5
        except ValueError:
            return 0.0
    elif answer_type == "set":
        p_set = {x.strip() for x in parsed.split(",") if x.strip() not in ("NONE", "ALREADY_ISOLATED")}
        g_set = {x.strip() for x in gold.split(",") if x.strip() not in ("NONE", "ALREADY_ISOLATED")}
        if len(p_set ^ g_set) == 1:
            return 0.5
    return 0.0
