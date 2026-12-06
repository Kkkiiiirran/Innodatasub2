"""Zero-drift automated claims audit recomputing every metric from disk artifacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from gen.schema import sha256_file


def audit_package(
    root: str | Path = ".",
    tasks_rel: str = "tasks/final/tasks.jsonl",
    manifest_rel: str = "tasks/final/manifest.json",
    selftest_rel: str = "evidence/selftest.json",
    responses_rel: str = "results/final/responses.jsonl",
    report_rel: str = "results/final/report.json",
    out_txt: str | Path | None = None,
) -> dict[str, Any]:
    """Recompute all counts, hashes, priors, selftest rates, and eval metrics directly from disk."""
    root_p = Path(root)
    failures: list[str] = []
    checks_run: dict[str, Any] = {}

    # 1. Audit tasks.jsonl & manifest.json
    tasks_p = root_p / tasks_rel
    manifest_p = root_p / manifest_rel
    if not tasks_p.exists() or not manifest_p.exists():
        # Fall back to pilot if final does not yet exist
        pilot_t = root_p / "tasks/pilot/tasks.jsonl"
        pilot_m = root_p / "tasks/pilot/manifest.json"
        if pilot_t.exists() and pilot_m.exists():
            tasks_p = pilot_t
            manifest_p = pilot_m

    if tasks_p.exists() and manifest_p.exists():
        records = [json.loads(l) for l in tasks_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

        if len(records) != manifest.get("accepted_tasks"):
            failures.append(
                f"tasks.jsonl count ({len(records)}) != manifest accepted_tasks ({manifest.get('accepted_tasks')})"
            )

        # Verify file SHA-256 hashes on disk
        hash_mismatches = 0
        for rec in records:
            img_p = root_p / rec["image"]
            data_p = root_p / rec["data_path"]
            if not img_p.exists() or sha256_file(str(img_p)) != rec["image_sha256"]:
                hash_mismatches += 1
            if not data_p.exists() or sha256_file(str(data_p)) != rec["data_sha256"]:
                hash_mismatches += 1
        if hash_mismatches > 0:
            failures.append(f"SHA-256 tamper mismatch on {hash_mismatches} artifact files")

        # Majority-prior check per discrete skill
        by_skill: dict[str, Counter[str]] = {}
        for rec in records:
            if rec["variant"] in ("base", "twin"):
                by_skill.setdefault(rec["skill"], Counter())[str(rec["ref_answer"])] += 1
        prior_rates = {}
        for sk, cnt in by_skill.items():
            tot = sum(cnt.values())
            top_val, top_c = cnt.most_common(1)[0]
            prior_rates[sk] = {"majority_value": top_val, "majority_rate": round(top_c / max(1, tot), 4), "n": tot}

        checks_run["dataset"] = {
            "tasks_path": str(tasks_p),
            "record_count": len(records),
            "hash_mismatches": hash_mismatches,
            "variant_counts": dict(Counter(r["variant"] for r in records)),
            "skill_counts": dict(Counter(r["skill"] for r in records)),
            "tier_counts": dict(Counter(r["tier"] for r in records)),
            "prior_rates": prior_rates,
        }
    else:
        failures.append("Missing both tasks/final and tasks/pilot artifacts")

    # 2. Audit selftest.json
    st_p = root_p / selftest_rel
    if st_p.exists():
        st = json.loads(st_p.read_text(encoding="utf-8"))
        if st.get("clean_witness_agreed") != st.get("clean_tasks"):
            failures.append("Selftest clean witness agreement < 100%")
        if st.get("mutations_caught") != st.get("total_mutations"):
            failures.append(
                f"Selftest caught {st.get('mutations_caught')}/{st.get('total_mutations')} mutations (< 100%)"
            )
        checks_run["selftest"] = st
    else:
        failures.append(f"Missing selftest artifact: {st_p}")

    # 3. Audit responses.jsonl vs report.json (if present)
    resp_p = root_p / responses_rel
    rep_p = root_p / report_rel
    if not resp_p.exists() and (root_p / "results/pilot/responses.jsonl").exists():
        resp_p = root_p / "results/pilot/responses.jsonl"
        rep_p = root_p / "results/pilot/report.json"

    if resp_p.exists() and rep_p.exists():
        from eval.report import load_tasks_and_responses

        _, scored_resps = load_tasks_and_responses(tasks_p, resp_p)
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        # Recompute overall per-(model, condition) accuracy independently from raw responses + tasks
        recomputed: dict[str, dict[str, Any]] = {}
        for row in scored_resps:
            key = f"{row['model']}::{row['condition']}"
            recomputed.setdefault(key, {"n": 0, "correct": 0})
            recomputed[key]["n"] += 1
            recomputed[key]["correct"] += int(bool(row.get("correct")))
        for k, v in recomputed.items():
            v["acc"] = round(v["correct"] / max(1, v["n"]), 4)

        reported_summary = rep.get("by_model_condition", {})
        for k, stats in recomputed.items():
            if k in reported_summary:
                if abs(stats["acc"] - reported_summary[k]["accuracy"]) > 1e-4 or stats["n"] != reported_summary[k]["n"]:
                    failures.append(f"Report drift on {k}: disk={stats} vs report={reported_summary[k]}")
        checks_run["eval_audit"] = {"responses_count": len(scored_resps), "recomputed": recomputed}

    result = {
        "passed": len(failures) == 0,
        "failures": failures,
        "checks": checks_run,
    }
    if out_txt is not None:
        out_p = root_p / out_txt if not Path(out_txt).is_absolute() else Path(out_txt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"AUDIT PASSED: {result['passed']}",
            f"FAILURES: {failures}",
            json.dumps(checks_run, indent=2),
        ]
        out_p.write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-drift claims audit over PipingFlow artifacts.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="evidence/audit.txt")
    args = parser.parse_args()
    res = audit_package(root=args.root, out_txt=args.out)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
