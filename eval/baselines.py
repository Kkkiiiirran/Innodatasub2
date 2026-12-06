"""Offline prior baseline, C0/C1/C3 causal attribution, twin pair metrics, and nuisance flip analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from eval.scoring import normalize_answer


def compute_majority_prior(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute stratified majority-class prior accuracy per skill and overall (on base+twin)."""
    eval_recs = [r for r in records if r.get("variant") in ("base", "twin")]
    if not eval_recs:
        eval_recs = records

    by_skill: dict[str, Counter[str]] = defaultdict(Counter)
    for r in eval_recs:
        ans = normalize_answer(str(r["ref_answer"]), r["answer_type"]) or str(r["ref_answer"])
        by_skill[r["skill"]][ans] += 1

    per_skill: dict[str, Any] = {}
    tot_correct = 0
    tot_n = 0
    for sk, cnt in sorted(by_skill.items()):
        n = sum(cnt.values())
        maj_val, maj_c = cnt.most_common(1)[0]
        per_skill[sk] = {
            "n": n,
            "unique_answers": len(cnt),
            "majority_answer": maj_val,
            "prior_accuracy": round(maj_c / max(1, n), 4),
        }
        tot_correct += maj_c
        tot_n += n

    return {
        "overall_prior_accuracy": round(tot_correct / max(1, tot_n), 4),
        "n": tot_n,
        "by_skill": per_skill,
    }


def aggregate_metrics(
    records: list[dict[str, Any]],
    responses: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate complete per-model C0/C1/C3, skill, tier, error taxonomy, twin, and nuisance metrics."""
    task_map = {r["task_id"]: r for r in records}

    by_mc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model_cond_skill: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    by_model_cond_tier: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    err_taxonomy: dict[str, Counter[str]] = defaultdict(Counter)

    for row in responses:
        mc = f"{row['model']}::{row['condition']}"
        by_mc[mc].append(row)
        t = task_map.get(row["task_id"], {})
        sk = t.get("skill", row.get("skill", "unknown"))
        tr = int(t.get("tier", row.get("tier", 0)))
        by_model_cond_skill[mc][sk].append(row)
        by_model_cond_tier[mc][tr].append(row)
        err_taxonomy[mc][row.get("error_type", "wrong")] += 1

    mc_summary: dict[str, Any] = {}
    for mc, rows in sorted(by_mc.items()):
        n = len(rows)
        corr = sum(1 for r in rows if r.get("correct"))
        finish_ok = sum(1 for r in rows if r.get("finish_reason") in ("stop", "end_turn", "STOP", "completed", None))
        mc_summary[mc] = {
            "n": n,
            "correct": corr,
            "accuracy": round(corr / max(1, n), 4),
            "error_counts": dict(err_taxonomy[mc]),
            "clean_finish_rate": round(finish_ok / max(1, n), 4),
            "by_skill": {
                sk: {
                    "n": len(srows),
                    "correct": sum(1 for x in srows if x.get("correct")),
                    "accuracy": round(sum(1 for x in srows if x.get("correct")) / max(1, len(srows)), 4),
                }
                for sk, srows in sorted(by_model_cond_skill[mc].items())
            },
            "by_tier": {
                str(tr): {
                    "n": len(trows),
                    "correct": sum(1 for x in trows if x.get("correct")),
                    "accuracy": round(sum(1 for x in trows if x.get("correct")) / max(1, len(trows)), 4),
                }
                for tr, trows in sorted(by_model_cond_tier[mc].items())
            },
        }

    # Causal C0/C1/C3 gaps + Twin pair metrics + Nuisance flip rates per model
    models = sorted({r["model"] for r in responses})
    causal_by_model: dict[str, Any] = {}

    for m in models:
        c0_rows = {r["task_id"]: r for r in by_mc.get(f"{m}::C0", [])}
        c1_rows = {r["task_id"]: r for r in by_mc.get(f"{m}::C1", [])}
        c3_rows = {r["task_id"]: r for r in by_mc.get(f"{m}::C3", [])}

        # Compare on matched task_ids when available
        matched_01 = sorted(set(c0_rows) & set(c1_rows))
        c0_acc = round(sum(1 for tid in matched_01 if c0_rows[tid]["correct"]) / max(1, len(matched_01)), 4) if matched_01 else None
        c1_m01 = round(sum(1 for tid in matched_01 if c1_rows[tid]["correct"]) / max(1, len(matched_01)), 4) if matched_01 else None
        multimodal_gain = round(c1_m01 - c0_acc, 4) if (c1_m01 is not None and c0_acc is not None) else None

        matched_13 = sorted(set(c1_rows) & set(c3_rows))
        c1_m13 = round(sum(1 for tid in matched_13 if c1_rows[tid]["correct"]) / max(1, len(matched_13)), 4) if matched_13 else None
        c3_acc = round(sum(1 for tid in matched_13 if c3_rows[tid]["correct"]) / max(1, len(matched_13)), 4) if matched_13 else None
        perception_gap = round(c3_acc - c1_m13, 4) if (c3_acc is not None and c1_m13 is not None) else None
        reasoning_gap = round(1.0 - c3_acc, 4) if c3_acc is not None else None

        # Counterfactual twin metrics on C1
        twins_by_group: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        nuisance_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        base_by_group: dict[str, dict[str, Any]] = {}

        for tid, row in c1_rows.items():
            rec = task_map.get(tid)
            if not rec:
                continue
            tg = rec["twin_group"]
            var = rec["variant"]
            if var in ("base", "twin"):
                twins_by_group[tg][var] = row
                if var == "base":
                    base_by_group[tg] = row

        for tid, row in c1_rows.items():
            rec = task_map.get(tid)
            if rec and rec["variant"].startswith("nuisance"):
                base_row = base_by_group.get(rec["twin_group"])
                if base_row is not None:
                    nuisance_pairs.append((base_row, row))

        twin_complete = [v for v in twins_by_group.values() if "base" in v and "twin" in v]
        pair_acc = (
            round(
                sum(1 for p in twin_complete if p["base"]["correct"] and p["twin"]["correct"])
                / max(1, len(twin_complete)),
                4,
            )
            if twin_complete
            else None
        )
        collapse_rate = (
            round(
                sum(
                    1
                    for p in twin_complete
                    if p["base"].get("parsed") is not None
                    and p["base"].get("parsed") == p["twin"].get("parsed")
                )
                / max(1, len(twin_complete)),
                4,
            )
            if twin_complete
            else None
        )
        visual_sensitivity = (
            round(
                sum(
                    1
                    for p in twin_complete
                    if p["base"].get("parsed") != p["twin"].get("parsed")
                )
                / max(1, len(twin_complete)),
                4,
            )
            if twin_complete
            else None
        )
        nuisance_flip_rate = (
            round(
                sum(1 for b, n in nuisance_pairs if b.get("parsed") != n.get("parsed"))
                / max(1, len(nuisance_pairs)),
                4,
            )
            if nuisance_pairs
            else None
        )

        # Optional resolution sweep conditions (e.g., C1_lowres vs C1_highres or matched C1)
        low_rows = by_mc.get(f"{m}::C1_lowres", [])
        high_rows = by_mc.get(f"{m}::C1_highres", [])
        if low_rows and not high_rows and c1_rows:
            high_rows = [c1_rows[r["task_id"]] for r in low_rows if r["task_id"] in c1_rows]
        res_ablation = None
        if low_rows and high_rows:
            low_ids = {r["task_id"] for r in low_rows} & {r["task_id"] for r in high_rows}
            m_low = [r for r in low_rows if r["task_id"] in low_ids] if low_ids else low_rows
            m_high = [r for r in high_rows if r["task_id"] in low_ids] if low_ids else high_rows
            res_ablation = {
                "lowres_acc": round(sum(1 for r in m_low if r["correct"]) / max(1, len(m_low)), 4),
                "highres_acc": round(sum(1 for r in m_high if r["correct"]) / max(1, len(m_high)), 4),
                "n_low": len(m_low),
                "n_high": len(m_high),
            }

        causal_by_model[m] = {
            "matched_c0_c1_n": len(matched_01),
            "c0_blind_acc": c0_acc,
            "c1_visual_matched_c0_acc": c1_m01,
            "multimodal_gain": multimodal_gain,
            "matched_c1_c3_n": len(matched_13),
            "c1_visual_matched_c3_acc": c1_m13,
            "c3_oracle_text_acc": c3_acc,
            "perception_gap_c3_minus_c1": perception_gap,
            "reasoning_gap_1_minus_c3": reasoning_gap,
            "twin_pairs_n": len(twin_complete),
            "twin_pair_accuracy": pair_acc,
            "twin_collapse_rate": collapse_rate,
            "visual_sensitivity": visual_sensitivity,
            "nuisance_pairs_n": len(nuisance_pairs),
            "nuisance_flip_rate": nuisance_flip_rate,
            "resolution_ablation": res_ablation,
        }

    return {
        "prior_baseline": compute_majority_prior(records),
        "by_model_condition": mc_summary,
        "causal_by_model": causal_by_model,
    }
