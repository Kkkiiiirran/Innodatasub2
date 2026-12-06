"""Tests for zero-JSON pixel witness, 8-check validation gauntlet, and nuisance preservation."""

from __future__ import annotations

from pathlib import Path

from factory.runner import build_dataset
from gen.layout import generate_task_family_bundle
from gen.renderer import render_scene
from gen.schema import SKILLS
from validate.witness import format_c3_oracle_state, solve_from_pixels


def test_witness_reads_only_png_without_json(tmp_path: Path) -> None:
    """Prove pixel witness works with zero data JSON present on disk."""
    bundles = generate_task_family_bundle(seed=44, tier=2, skill="fault_impact_flow", include_twin=True)
    for b in bundles:
        png = tmp_path / f"{b.task_id}.png"
        render_scene(b.scene, png)
        assert not any(tmp_path.glob("*.json"))
        ans, pg = solve_from_pixels(png, b.skill, b.params)
        assert ans == b.ref_answer
        c3 = format_c3_oracle_state(pg)
        assert "STRUCTURED P&ID STATE" in c3
        assert "S-1" in c3


def test_nuisance_transforms_preserve_witness_answer(tmp_path: Path) -> None:
    for nuis in ("nuisance_theme", "nuisance_border", "nuisance_jpeg"):
        bundles = generate_task_family_bundle(
            seed=71, tier=2, skill="cross_contamination", include_twin=False, nuisance_kind=nuis
        )
        n_bundle = [b for b in bundles if b.variant == nuis][0]
        png = tmp_path / f"{n_bundle.task_id}.png"
        render_scene(n_bundle.scene, png, nuisance_kind=nuis)
        ans, _ = solve_from_pixels(png, n_bundle.skill, n_bundle.params)
        assert ans == n_bundle.ref_answer


def test_factory_passes_all_8_checks(tmp_path: Path) -> None:
    manifest = build_dataset(
        out_dir=tmp_path,
        seed=909,
        base_count=5,
        tiers=(1, 2, 3),
        include_twins=True,
        include_nuisance=True,
        repro_sample=2,
    )
    assert manifest["accepted_base_groups"] == 5
    assert manifest["accepted_tasks"] >= 10
    tasks_lines = [l for l in (tmp_path / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(tasks_lines) == manifest["accepted_tasks"]
