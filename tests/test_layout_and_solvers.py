"""Unit tests for PipingFlow scene sampling, dual independent solvers, and counterfactual twins."""

from __future__ import annotations

import pytest

from gen.layout import generate_task_family_bundle
from gen.schema import SKILLS
from gen.solver import solve_independent, solve_primary


@pytest.mark.parametrize("skill", SKILLS)
def test_all_skills_solve_primary_equals_independent(skill: str) -> None:
    for tier in (1, 2, 3):
        bundles = generate_task_family_bundle(seed=100 + tier, tier=tier, skill=skill, include_twin=True)
        base = [b for b in bundles if b.variant == "base"][0]
        twin = [b for b in bundles if b.variant == "twin"][0]

        p_base = solve_primary(base.scene, base.skill, base.params)["answer"]
        i_base = solve_independent(base.scene.to_dict(), base.skill, base.params)
        assert p_base == i_base == base.ref_answer

        p_twin = solve_primary(twin.scene, twin.skill, twin.params)["answer"]
        i_twin = solve_independent(twin.scene.to_dict(), twin.skill, twin.params)
        assert p_twin == i_twin == twin.ref_answer

        assert base.question == twin.question
        assert base.ref_answer != twin.ref_answer
