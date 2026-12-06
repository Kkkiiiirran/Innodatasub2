"""Seeded task factory runner with data-first ordering, 8-check gate, and rejection funnel."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from gen.layout import TaskBundle, generate_task_family_bundle
from gen.renderer import render_scene
from gen.schema import REFERENCES, SKILLS, canonical_json_bytes, sha256_bytes, sha256_file
from validate.checks import validate_task_record
from validate.witness import extract_graph_from_pixels, format_c3_oracle_state


NUISANCE_MODES = ("nuisance_theme", "nuisance_border", "nuisance_jpeg")


def build_dataset(
    out_dir: str | Path,
    seed: int = 2026,
    base_count: int = 30,
    tiers: tuple[int, ...] = (1, 2, 3),
    include_twins: bool = True,
    include_nuisance: bool = True,
    repro_sample: int = 5,
) -> dict[str, Any]:
    """Generate, render, verify, and freeze a validated PipingFlow task bundle."""
    out_root = Path(out_dir)
    data_dir = out_root / "data"
    clean_dir = out_root / "clean"
    images_dir = out_root / "images"
    for d in (out_root, data_dir, clean_dir, images_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Track balanced discrete answers across base+twin groups
    rejection_funnel: Counter[str] = Counter()
    seen_hashes: list[tuple[str, int]] = []
    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        base_accepted = 0
        attempt_idx = 0
        max_attempts = max(base_count * 6, 80)

        while base_accepted < base_count and attempt_idx < max_attempts:
            tier = tiers[attempt_idx % len(tiers)]
            skill = SKILLS[attempt_idx % len(SKILLS)]
            cur_seed = seed + attempt_idx * 131
            attempt_idx += 1

            nuis = NUISANCE_MODES[base_accepted % len(NUISANCE_MODES)] if (include_nuisance and base_accepted % 2 == 0) else None
            try:
                bundles = generate_task_family_bundle(
                    seed=cur_seed,
                    tier=tier,
                    skill=skill,
                    include_twin=include_twins,
                    nuisance_kind=nuis,
                )
            except Exception as exc:
                rejection_funnel[f"gen_error:{type(exc).__name__}"] += 1
                continue

            # Map twin counterparts inside this group
            by_variant = {b.variant: b for b in bundles}
            base_b = by_variant.get("base")
            twin_b = by_variant.get("twin")

            group_records: list[dict[str, Any]] = []
            group_hashes: list[tuple[str, int]] = []
            group_ok = True

            for b in bundles:
                tid = b.task_id
                data_path = data_dir / f"{tid}.json"
                clean_png = clean_dir / f"{tid}.png"
                img_png = images_dir / f"{tid}.png"

                # 1. Data-first: write canonical data JSON BEFORE rendering PNG
                data_bytes = canonical_json_bytes(b.scene.to_dict())
                data_sha = sha256_bytes(data_bytes)
                data_path.write_bytes(data_bytes)

                # 2. Render clean canonical PNG (used by render_matches_data & pixel witness)
                render_meta = render_scene(b.scene, clean_png, nuisance_kind=None)
                if b.nuisance_kind in ("nuisance_border", "nuisance_jpeg"):
                    render_scene(b.scene, img_png, nuisance_kind=b.nuisance_kind)
                else:
                    shutil.copy2(clean_png, img_png)

                img_sha = sha256_file(str(img_png))

                # Extract C3 oracle-perception structured text strictly from the image witness
                pg = extract_graph_from_pixels(img_png)
                c3_state_text = format_c3_oracle_state(pg)

                # Store relative paths relative to package root if inside task2/piping_flow, else out_root parent
                rel_base = out_root.parent.parent if out_root.parent.name == "tasks" else out_root
                rec: dict[str, Any] = {
                    "task_id": tid,
                    "seed": b.seed,
                    "tier": b.tier,
                    "skill": b.skill,
                    "question": b.question,
                    "answer_type": b.answer_type,
                    "ref_answer": b.ref_answer,
                    "params": b.params,
                    "steps": b.steps,
                    "decoy_answers": b.decoy_answers,
                    "variant": b.variant,
                    "twin_group": b.twin_group,
                    "nuisance_kind": b.nuisance_kind,
                    "c3_state": c3_state_text,
                    "references": REFERENCES,
                    "data_sha256": data_sha,
                    "image_sha256": img_sha,
                    "data_path": data_path.relative_to(rel_base).as_posix() if data_path.is_relative_to(rel_base) else str(data_path),
                    "clean_image": clean_png.relative_to(rel_base).as_posix() if clean_png.is_relative_to(rel_base) else str(clean_png),
                    "image": img_png.relative_to(rel_base).as_posix() if img_png.is_relative_to(rel_base) else str(img_png),
                }

                # Pass absolute paths temporarily for validation checks
                val_rec = dict(rec)
                val_rec["data_path"] = str(data_path)
                val_rec["clean_image"] = str(clean_png)
                val_rec["image"] = str(img_png)

                counterpart = twin_b if b.variant == "base" else (base_b if b.variant == "twin" else None)
                do_repro = (len(records) + len(group_records)) < repro_sample
                rep, dhash = validate_task_record(
                    record=val_rec,
                    bundle=b,
                    render_meta=render_meta,
                    clean_png_path=clean_png,
                    twin_counterpart=counterpart,
                    seen_hashes=seen_hashes,
                    check_repro=do_repro,
                    tmp_dir=tmp_dir,
                )
                if not rep.passed:
                    for fc in rep.failed_checks:
                        rejection_funnel[f"check_fail:{fc}"] += 1
                    group_ok = False
                    break

                rec["dhash64"] = f"{dhash:016x}"
                rec["checks_passed"] = [c.name for c in rep.checks]
                group_records.append(rec)
                if b.variant == "base":
                    group_hashes.append((tid, dhash))

            if not group_ok:
                # Clean up rejected partial artifacts
                for b in bundles:
                    for p in (
                        data_dir / f"{b.task_id}.json",
                        clean_dir / f"{b.task_id}.png",
                        images_dir / f"{b.task_id}.png",
                    ):
                        p.unlink(missing_ok=True)
                continue

            records.extend(group_records)
            seen_hashes.extend(group_hashes)
            base_accepted += 1
            rejection_funnel["accepted_groups"] += 1

    tasks_jsonl = out_root / "tasks.jsonl"
    tasks_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )

    manifest = {
        "family": "piping_flow",
        "seed": seed,
        "requested_base_count": base_count,
        "accepted_base_groups": base_accepted,
        "accepted_tasks": len(records),
        "tiers": list(tiers),
        "include_twins": include_twins,
        "include_nuisance": include_nuisance,
        "variant_counts": dict(Counter(r["variant"] for r in records)),
        "skill_counts": dict(Counter(r["skill"] for r in records)),
        "tier_counts": dict(Counter(r["tier"] for r in records)),
        "rejection_funnel": dict(rejection_funnel),
        "tasks_jsonl_sha256": sha256_file(str(tasks_jsonl)),
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
