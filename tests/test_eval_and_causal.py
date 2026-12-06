"""Tests for strict scoring, error taxonomy, C0/C1/C3 causal metrics, invariance, redlite, and claims audit."""

from __future__ import annotations

import json
from pathlib import Path

from eval.invariance import check_label_free_invariance
from eval.redlite_adapter import export_redlite_bundle
from eval.report import generate_reports
from eval.scoring import score_response
from factory.runner import build_dataset
from validate.audit import audit_package


def test_strict_scorer_hedges_and_taxonomy() -> None:
    assert score_response("Reasoning...\nFINAL ANSWER: T-2, T-1", "T-1, T-2", "set")["correct"] is True
    assert score_response("FINAL ANSWER: V-01 or V-02", "V-01", "mcq")["error_type"] == "unparsed"
    assert score_response("FINAL ANSWER: YES or NO", "YES", "yes_no")["error_type"] == "unparsed"
    assert score_response("FINAL ANSWER: 100-120", "120", "integer")["error_type"] == "unparsed"

    decoy = score_response("FINAL ANSWER: 180", "120", "integer", decoy_answers=["180"])
    assert decoy["correct"] is False
    assert decoy["error_type"] == "planted_decoy"

    off1 = score_response("FINAL ANSWER: 121", "120", "integer")
    assert off1["error_type"] == "off_by_one"

    near = score_response("FINAL ANSWER: 128", "120", "integer")
    assert near["error_type"] == "near_miss"

    set_off1 = score_response("FINAL ANSWER: T-1", "T-1, T-2", "set")
    assert set_off1["error_type"] == "off_by_one"


def test_causal_report_redlite_and_zero_drift_audit(tmp_path: Path) -> None:
    build_dataset(
        out_dir=tmp_path / "tasks/final",
        seed=555,
        base_count=4,
        tiers=(1, 2),
        include_twins=True,
        include_nuisance=True,
        repro_sample=1,
    )
    st_path = tmp_path / "evidence/selftest.json"
    st_path.parent.mkdir(parents=True, exist_ok=True)
    st_path.write_text(
        json.dumps({"clean_tasks": 4, "clean_witness_agreed": 4, "total_mutations": 20, "mutations_caught": 20}),
        encoding="utf-8",
    )

    tasks = [
        json.loads(l)
        for l in (tmp_path / "tasks/final/tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Simulate synthetic responses across C0, C1, C3 to verify metrics & zero-drift audit
    resps = []
    for t in tasks:
        # C0 blind fails on all
        resps.append({"model": "mock-vlm", "task_id": t["task_id"], "condition": "C0", "status": "ok", "response": "FINAL ANSWER: NONE", "finish_reason": "stop"})
        # C1 visual gets 50%
        c1_ok = t["variant"] == "base"
        resps.append({"model": "mock-vlm", "task_id": t["task_id"], "condition": "C1", "status": "ok", "response": f"FINAL ANSWER: {t['ref_answer'] if c1_ok else 'WRONG_VAL'}", "finish_reason": "stop"})
        # C3 oracle gets 100%
        resps.append({"model": "mock-vlm", "task_id": t["task_id"], "condition": "C3", "status": "ok", "response": f"FINAL ANSWER: {t['ref_answer']}", "finish_reason": "stop"})
        if t["variant"] == "base":
            resps.append({"model": "mock-vlm", "task_id": t["task_id"], "condition": "C1_lowres", "status": "ok", "response": "FINAL ANSWER: WRONG_VAL", "finish_reason": "stop"})

    resp_p = tmp_path / "results/final/responses.jsonl"
    resp_p.parent.mkdir(parents=True, exist_ok=True)
    resp_p.write_text("\n".join(json.dumps(r) for r in resps) + "\n", encoding="utf-8")

    rep = generate_reports(tmp_path / "tasks/final/tasks.jsonl", resp_p, tmp_path / "results/final")
    assert (tmp_path / "results/final/responses.csv").exists()
    assert (tmp_path / "results/final/report.html").exists()
    assert (tmp_path / "results/final/report.md").exists()
    assert rep["causal_by_model"]["mock-vlm"]["perception_gap_c3_minus_c1"] > 0.0
    assert rep["causal_by_model"]["mock-vlm"]["resolution_ablation"]["highres_acc"] == 1.0
    assert rep["causal_by_model"]["mock-vlm"]["resolution_ablation"]["lowres_acc"] == 0.0

    rl = export_redlite_bundle(tmp_path / "tasks/final/tasks.jsonl", resp_p, tmp_path / "results/final/redlite")
    assert rl["dataset_records"] == len(tasks)
    assert rl["run_records"] == len(resps)

    audit = audit_package(root=tmp_path)
    assert audit["passed"] is True, audit["failures"]

    # Label-free invariance check
    first_img = tmp_path / tasks[0]["image"]
    inv_ok = check_label_free_invariance(first_img, tasks[0]["question"], tasks[0]["answer_type"], lambda q, p: f"FINAL ANSWER: {tasks[0]['ref_answer']}", tmp_path / "inv_ok")
    assert inv_ok["invariant"] is True
    inv_bad = check_label_free_invariance(first_img, tasks[0]["question"], tasks[0]["answer_type"], lambda q, p: "FINAL ANSWER: YES" if "pad48" in p.name else "FINAL ANSWER: NO", tmp_path / "inv_bad")
    assert inv_bad["provably_erroneous"] is True
