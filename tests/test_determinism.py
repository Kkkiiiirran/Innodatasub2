"""Tests for deterministic seeded rebuild reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

from factory.runner import build_dataset


def test_deterministic_seeded_rebuild(tmp_path: Path) -> None:
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    m1 = build_dataset(d1, seed=777, base_count=3, tiers=(1, 2, 3), include_twins=True, include_nuisance=True, repro_sample=0)
    m2 = build_dataset(d2, seed=777, base_count=3, tiers=(1, 2, 3), include_twins=True, include_nuisance=True, repro_sample=0)

    assert m1["tasks_jsonl_sha256"] == m2["tasks_jsonl_sha256"]
    t1 = [json.loads(l) for l in (d1 / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    t2 = [json.loads(l) for l in (d2 / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(t1) == len(t2)
    for r1, r2 in zip(t1, t2):
        assert r1["data_sha256"] == r2["data_sha256"]
        assert r1["image_sha256"] == r2["image_sha256"]
