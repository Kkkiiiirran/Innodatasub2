"""CLI entrypoint for PipingFlow task generation, tamper verification, rebuild check, and RL export."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from factory.runner import build_dataset
from gen.schema import sha256_file
from validate.audit import audit_package


def cmd_generate(args: argparse.Namespace) -> None:
    tiers = tuple(int(t.strip()) for t in args.tiers.split(",") if t.strip())
    manifest = build_dataset(
        out_dir=args.out,
        seed=args.seed,
        base_count=args.count,
        tiers=tiers,
        include_twins=args.include_twins,
        include_nuisance=args.include_nuisance,
        repro_sample=args.repro_sample,
    )
    print(json.dumps(manifest, indent=2))


def cmd_verify(args: argparse.Namespace) -> None:
    root = Path(args.root)
    res = audit_package(root=root, tasks_rel=f"{args.bundle}/tasks.jsonl", manifest_rel=f"{args.bundle}/manifest.json")
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


def cmd_rebuild_check(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        m1 = build_dataset(d1, seed=args.seed, base_count=args.count, include_twins=True, include_nuisance=False, repro_sample=0)
        m2 = build_dataset(d2, seed=args.seed, base_count=args.count, include_twins=True, include_nuisance=False, repro_sample=0)
        t1 = [json.loads(l) for l in (Path(d1) / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        t2 = [json.loads(l) for l in (Path(d2) / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(t1) == len(t2) and len(t1) > 0, "Empty or mismatched rebuild count"
        byte_diffs = 0
        data_diffs = 0
        for r1, r2 in zip(t1, t2):
            if r1["data_sha256"] != r2["data_sha256"]:
                data_diffs += 1
            if r1["image_sha256"] != r2["image_sha256"]:
                byte_diffs += 1
        out = {
            "seed": args.seed,
            "tasks_checked": len(t1),
            "data_sha_diffs": data_diffs,
            "image_sha_diffs": byte_diffs,
            "exact_byte_reproducible": data_diffs == 0 and byte_diffs == 0,
            "manifest_tasks_sha_equal": m1["tasks_jsonl_sha256"] == m2["tasks_jsonl_sha256"],
        }
        print(json.dumps(out, indent=2))
        if data_diffs != 0 or byte_diffs != 0:
            raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="piping-flow", description="PipingFlow Task Factory CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate and verify a PipingFlow bundle")
    p_gen.add_argument("--out", required=True)
    p_gen.add_argument("--seed", type=int, default=2026)
    p_gen.add_argument("--count", type=int, default=30, help="Number of base task groups")
    p_gen.add_argument("--tiers", default="1,2,3")
    p_gen.add_argument("--include-twins", action="store_true")
    p_gen.add_argument("--include-nuisance", action="store_true")
    p_gen.add_argument("--repro-sample", type=int, default=5)
    p_gen.set_defaults(func=cmd_generate)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 integrity and claims of a bundle")
    p_ver.add_argument("--root", default=".")
    p_ver.add_argument("--bundle", default="tasks/final")
    p_ver.set_defaults(func=cmd_verify)

    p_rb = sub.add_parser("rebuild-check", help="Check byte-identical deterministic rebuild")
    p_rb.add_argument("--seed", type=int, default=101)
    p_rb.add_argument("--count", type=int, default=10)
    p_rb.set_defaults(func=cmd_rebuild_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
