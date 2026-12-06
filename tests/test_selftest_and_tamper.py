"""Tests for mutation self-test and SHA-256 tamper detection in claims audit."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from factory.runner import build_dataset
from validate.audit import audit_package
from validate.selftest import run_mutation_selftest


def test_mutation_selftest_catches_100_percent() -> None:
    rep = run_mutation_selftest(count=3)
    assert rep["clean_witness_agreed"] == rep["clean_tasks"] == 3
    assert rep["total_mutations"] >= 12
    assert rep["mutations_caught"] == rep["total_mutations"]


def test_audit_catches_tampered_png(tmp_path: Path) -> None:
    build_dataset(
        out_dir=tmp_path / "tasks/final",
        seed=303,
        base_count=2,
        tiers=(1, 2),
        include_twins=True,
        include_nuisance=False,
        repro_sample=1,
    )
    st_path = tmp_path / "evidence/selftest.json"
    st_path.parent.mkdir(parents=True, exist_ok=True)
    st_path.write_text(
        json.dumps({"clean_tasks": 2, "clean_witness_agreed": 2, "total_mutations": 10, "mutations_caught": 10}),
        encoding="utf-8",
    )
    # Clean audit passes
    ok_res = audit_package(root=tmp_path)
    assert ok_res["passed"] is True

    # Tamper with one PNG on disk -> audit must catch SHA-256 mismatch
    first_png = sorted((tmp_path / "tasks/final/images").glob("*.png"))[0]
    img = Image.open(first_png).convert("RGB")
    img.putpixel((10, 10), (255, 0, 0))
    img.save(first_png, format="PNG")

    bad_res = audit_package(root=tmp_path)
    assert bad_res["passed"] is False
    assert any("SHA-256" in f for f in bad_res["failures"])
