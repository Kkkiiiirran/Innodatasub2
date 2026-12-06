"""Strict deterministic answer parser, grader, and error taxonomy for PipingFlow."""

from __future__ import annotations

import re
from typing import Any


HEDGE_RE = re.compile(
    r"\b(?:or|either|maybe|approximately|approx|around|between|possibly)\b",
    re.IGNORECASE,
)


def extract_final_answer(raw_text: str) -> tuple[str | None, str]:
    """Extract raw candidate answer from FINAL ANSWER: line (with clean boxed fallback)."""
    if not raw_text or not raw_text.strip():
        return None, "empty"

    # Prefer the LAST occurrence of FINAL ANSWER: ...
    matches = re.findall(r"FINAL\s+ANSWER\s*:\s*(.+)", raw_text, flags=re.IGNORECASE)
    if matches:
        cand = matches[-1].strip()
        cand = cand.strip("`*_\"' ")
        cand = re.sub(r"[.\s]+$", "", cand)
        return cand, "final_answer_line"

    # Fallback: \boxed{...}
    boxed = re.findall(r"\\boxed\{([^}]+)\}", raw_text)
    if boxed:
        return boxed[-1].strip(), "boxed_fallback"

    return None, "missing_final_answer"


def normalize_answer(raw_cand: str | None, answer_type: str) -> str | None:
    """Normalize parsed answer string cleanly; return None on hedges or unparseable syntax."""
    if raw_cand is None:
        return None
    s = raw_cand.strip()
    if not s:
        return None

    # Reject explicit hedges ("V-01 or V-02", "YES or NO", "100 or 120")
    if HEDGE_RE.search(s) or "/" in s:
        return None

    # Strip trailing unit phrases like "LPM" or "L/min"
    s = re.sub(r"\s*(?:LPM|L/min|liters?\s*per\s*minute)\b", "", s, flags=re.IGNORECASE).strip()

    if answer_type == "yes_no":
        up = s.upper().strip(".")
        if up in ("YES", "TRUE"):
            return "YES"
        if up in ("NO", "FALSE"):
            return "NO"
        return None

    if answer_type == "integer":
        # Must contain a single clean integer (no ranges like "100-120")
        if re.fullmatch(r"[+-]?\d+", s):
            return str(int(s))
        m = re.fullmatch(r"([+-]?\d+)\s*(?:\.\d+)?", s)
        if m and float(s).is_integer():
            return str(int(float(s)))
        return None

    if answer_type == "set":
        up = s.upper().strip(".")
        if up in ("NONE", "NO TANKS", "NO_TANKS", "EMPTY", "0", "ALREADY_ISOLATED", "ALREADY ISOLATED"):
            return "ALREADY_ISOLATED" if "ALREADY" in up else "NONE"
        tokens = [t.strip(" []()") for t in re.split(r"[,;]+", up) if t.strip(" []()")]
        if not tokens:
            return None
        normed: list[str] = []
        for tok in tokens:
            # Canonicalize V1 / V-1 -> V-01, T1 -> T-1, S1 -> S-1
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
        if m_v:
            return f"V-{int(m_v.group(1)):02d}"
        return up

    return s.upper()


def score_response(
    raw_text: str,
    ref_answer: str,
    answer_type: str,
    decoy_answers: list[str] | None = None,
) -> dict[str, Any]:
    """Strictly grade a model response and classify its error taxonomy."""
    cand, parse_src = extract_final_answer(raw_text)
    parsed = normalize_answer(cand, answer_type)
    gold = normalize_answer(ref_answer, answer_type) or ref_answer

    if parsed is None:
        return {
            "parsed": None,
            "correct": False,
            "error_type": "unparsed",
            "parse_source": parse_src,
        }

    if parsed == gold:
        return {
            "parsed": parsed,
            "correct": True,
            "error_type": "correct",
            "parse_source": parse_src,
        }

    norm_decoys = {
        normalize_answer(d, answer_type) or d for d in (decoy_answers or [])
    }
    if parsed in norm_decoys:
        return {
            "parsed": parsed,
            "correct": False,
            "error_type": "planted_decoy",
            "parse_source": parse_src,
        }

    if answer_type == "integer":
        try:
            p_i = int(parsed)
            g_i = int(gold)
            diff = abs(p_i - g_i)
            if diff <= 1:
                err = "off_by_one"
            elif diff <= max(12, int(0.15 * max(1, abs(g_i)))):
                err = "near_miss"
            else:
                err = "wrong"
        except ValueError:
            err = "wrong"
    elif answer_type == "set":
        p_set = set(x.strip() for x in parsed.split(",") if x.strip() not in ("NONE", "ALREADY_ISOLATED"))
        g_set = set(x.strip() for x in gold.split(",") if x.strip() not in ("NONE", "ALREADY_ISOLATED"))
        sym_diff = len(p_set ^ g_set)
        err = "off_by_one" if sym_diff == 1 else "wrong"
    else:
        err = "wrong"

    return {
        "parsed": parsed,
        "correct": False,
        "error_type": err,
        "parse_source": parse_src,
    }
