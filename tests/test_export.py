"""Tests for standalone RL verifier (trap-aware shaping) and SFT pack export."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from export.exporter import export_product_pack
from factory.runner import build_dataset


def test_rl_sft_export_and_trap_shaping(tmp_path: Path) -> None:
    build_dataset(
        out_dir=tmp_path / "tasks",
        seed=812,
        base_count=3,
        tiers=(1, 2),
        include_twins=True,
        include_nuisance=False,
        repro_sample=0,
    )
    pack_dir = tmp_path / "pack"
    man = export_product_pack(tmp_path / "tasks/tasks.jsonl", pack_dir)
    assert man["envs_count"] == man["sft_count"] >= 6

    spec = importlib.util.spec_from_file_location("standalone_verifier", pack_dir / "verifier.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    envs = [json.loads(l) for l in (pack_dir / "envs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sfts = [json.loads(l) for l in (pack_dir / "sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for e, s in zip(envs, sfts):
        assert mod.reward(e, s["completion"], shaped=False) == 1.0
        assert mod.reward(e, s["completion"], shaped=True) == 1.0
        for d in e["reward_spec"]["decoy_answers"]:
            assert mod.reward(e, f"FINAL ANSWER: {d}", shaped=True) == 0.0
