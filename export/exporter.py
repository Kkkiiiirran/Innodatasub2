"""Data-vendor RL environment & SFT worked-solution exporter for PipingFlow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from gen.schema import sha256_file


VERIFIER_TEMPLATE = '''"""Zero-dependency standalone RL reward verifier for PipingFlow tasks."""

from __future__ import annotations

import re
from typing import Any

HEDGE_RE = re.compile(
    r"\\b(?:or|either|maybe|approximately|approx|around|between|possibly)\\b",
    re.IGNORECASE,
)


def extract_final_answer(raw_text: str) -> str | None:
    if not raw_text or not raw_text.strip():
        return None
    matches = re.findall(r"FINAL\\s+ANSWER\\s*:\\s*(.+)", raw_text, flags=re.IGNORECASE)
    if matches:
        cand = matches[-1].strip().strip("`*_\\"' ")
        return re.sub(r"[.\\s]+$", "", cand)
    boxed = re.findall(r"\\\\boxed\\{([^}]+)\\}", raw_text)
    if boxed:
        return boxed[-1].strip()
    return None


def normalize_answer(raw_cand: str | None, answer_type: str) -> str | None:
    if raw_cand is None:
        return None
    s = raw_cand.strip()
    if not s or HEDGE_RE.search(s) or "/" in s:
        return None
    s = re.sub(r"\\s*(?:LPM|L/min|liters?\\s*per\\s*minute)\\b", "", s, flags=re.IGNORECASE).strip()

    if answer_type == "yes_no":
        up = s.upper().strip(".")
        return "YES" if up in ("YES", "TRUE") else ("NO" if up in ("NO", "FALSE") else None)
    if answer_type == "integer":
        if re.fullmatch(r"[+-]?\\d+", s):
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
            m_v = re.fullmatch(r"V-?0*(\\d+)", tok)
            m_t = re.fullmatch(r"T-?0*(\\d+)", tok)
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
        m_v = re.fullmatch(r"V-?0*(\\d+)", up)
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
'''


def _synthesize_worked_solution(task: dict[str, Any]) -> str:
    """Deterministically build a step-by-step CoT trace from verified scene steps."""
    sk = task["skill"]
    st = task.get("steps", {})
    ans = task["ref_answer"]

    if sk == "reachable_sinks":
        src = st.get("source_id", "source")
        nodes = st.get("reachable_nodes", [])
        sinks = st.get("reachable_sinks", [])
        body = (
            f"1. Start tracing from feed header {src} along open valves and forward check valves.\n"
            f"2. Crossing pipes without a solid junction dot stay isolated; active reachable nodes include {len(nodes)} junctions/units.\n"
            f"3. The downstream tanks reached by {src} are: {', '.join(sinks) if sinks else 'NONE'}."
        )
    elif sk == "cross_contamination":
        src = st.get("source_id")
        tgt = st.get("target_id")
        path = st.get("path", [])
        if path:
            body = (
                f"1. Trace active open-valve paths from {src} respecting check-valve directions and dot junctions.\n"
                f"2. Valid active flow path exists: {' -> '.join(path)} leading to {tgt}."
            )
        else:
            body = (
                f"1. Trace every open branch out of {src} respecting closed valves, check-valve directions, and non-dot crossings.\n"
                f"2. No continuous open path reaches {tgt}."
            )
    elif sk == "valve_isolation_min":
        src = st.get("source_id")
        tgt = st.get("target_id")
        prot = st.get("protect_id")
        prot_note = f" while leaving tank {prot} supplied" if prot else ""
        body = (
            f"1. Enumerate all active flow paths from {src} to {tgt} through currently OPEN valves.\n"
            f"2. Identify the unique minimal cut set of OPEN valves that severs every path to {tgt}{prot_note}.\n"
            f"3. Minimal isolation valve set: {ans}."
        )
    elif sk == "fault_impact_flow":
        fv = ", ".join(st.get("fault_valves", []))
        tgt = st.get("target_id")
        per_src = st.get("per_source", {})
        parts = []
        for sid, info in sorted(per_src.items()):
            rs = info.get("reached_sinks_after_fault", [])
            parts.append(
                f"{sid} ({info.get('nominal_lpm')} LPM) reaches {len(rs)} tank(s) {rs} -> contributes {info.get('share_to_target')} LPM to {tgt}"
            )
        body = (
            f"1. Close faulted valve(s) {fv} in the flow network.\n"
            "2. Recompute reachable downstream tanks per feed header:\n   - "
            + "\n   - ".join(parts)
            + f"\n3. Summing flows into {tgt} gives {ans} LPM."
        )
    elif sk == "single_point_bottleneck":
        src = st.get("source_id")
        tgt = st.get("target_id")
        cands = st.get("candidates", [])
        body = (
            f"1. Test each candidate OPEN valve in {cands} individually on routes from {src} to {tgt}.\n"
            f"2. Branches with active bypass loops across non-dot crossings remain fed; single bottleneck: {ans}."
        )
    else:
        body = f"1. Trace P&ID connectivity cleanly to obtain {ans}."

    return f"{body}\nFINAL ANSWER: {ans}"


def export_product_pack(
    tasks_jsonl: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Export validated tasks into RL envs.jsonl, standalone verifier.py, and verified sft.jsonl."""
    tasks_p = Path(tasks_jsonl)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(l) for l in tasks_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 1. Write standalone verifier.py and dynamically import/verify every SFT example against it!
    verifier_path = out_p / "verifier.py"
    verifier_path.write_text(VERIFIER_TEMPLATE, encoding="utf-8")

    ns: dict[str, Any] = {}
    exec(VERIFIER_TEMPLATE, ns)
    reward_fn = ns["reward"]

    envs_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []

    for t in tasks:
        env_rec = {
            "task_id": t["task_id"],
            "seed": t["seed"],
            "tier": t["tier"],
            "skill": t["skill"],
            "variant": t["variant"],
            "twin_group": t["twin_group"],
            "prompt": t["question"],
            "image": t["image"],
            "image_sha256": t["image_sha256"],
            "data_sha256": t["data_sha256"],
            "checks_passed": t.get("checks_passed", []),
            "reward_spec": {
                "answer_type": t["answer_type"],
                "ref_answer": t["ref_answer"],
                "decoy_answers": t.get("decoy_answers", []),
            },
        }
        envs_rows.append(env_rec)

        completion = _synthesize_worked_solution(t)
        r_score = reward_fn(env_rec, completion, shaped=False)
        if r_score != 1.0:
            raise ValueError(f"Exported SFT solution failed verifier self-check on {t['task_id']}: {r_score}")

        # Verify trap-aware shaping gives 0.0 for planted decoys
        for d in t.get("decoy_answers", []):
            d_score = reward_fn(env_rec, f"FINAL ANSWER: {d}", shaped=True)
            if d_score != 0.0:
                raise ValueError(f"Planted decoy {d} received non-zero shaped reward {d_score} on {t['task_id']}")

        sft_rows.append(
            {
                "task_id": t["task_id"],
                "skill": t["skill"],
                "tier": t["tier"],
                "prompt": t["question"],
                "image": t["image"],
                "completion": completion,
                "ref_answer": t["ref_answer"],
                "verified_reward": r_score,
            }
        )

    envs_p = out_p / "envs.jsonl"
    sft_p = out_p / "sft.jsonl"
    envs_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in envs_rows) + ("\n" if envs_rows else ""), encoding="utf-8")
    sft_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")

    manifest = {
        "family": "piping_flow",
        "envs_count": len(envs_rows),
        "sft_count": len(sft_rows),
        "envs_sha256": sha256_file(str(envs_p)),
        "sft_sha256": sha256_file(str(sft_p)),
        "verifier_sha256": sha256_file(str(verifier_path)),
    }
    (out_p / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PipingFlow RL + SFT sample pack.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out", default="product/sample_pack")
    args = parser.parse_args()
    rep = export_product_pack(args.tasks, args.out)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
