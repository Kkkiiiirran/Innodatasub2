"""Mutation and tamper self-test harness for PipingFlow pixel witness."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gen.layout import generate_task_family_bundle
from gen.renderer import render_scene
from gen.schema import SKILLS
from validate.witness import PixelGraph, extract_graph_from_pixels, solve_from_pixels


def _graph_signature(pg: PixelGraph) -> dict[str, Any]:
    return {
        "units": {k: (v.kind, v.flow_lpm) for k, v in sorted(pg.units.items())},
        "valves": {k: v.is_open for k, v in sorted(pg.valves.items())},
        "checks": {k: v.direction for k, v in sorted(pg.checks.items())},
        "junctions": sorted(pg.junctions),
        "crossings": sorted(pg.crossings),
        "edges": sorted((m["u"], m["v"], tuple(m["valves"]), m["all_open"], m["allow_uv"], m["allow_vu"]) for m in pg.all_edges_meta),
    }


def _mutate_flip_valve(arr: np.ndarray, scene: Any) -> tuple[np.ndarray, str] | None:
    if not scene.valves:
        return None
    v = scene.valves[0]
    mut = arr.copy()
    # Flip hollow white -> solid black, OR filled dark -> hollow white inside wings
    if v.is_open:
        if v.orientation == "H":
            mut[v.py - 6 : v.py + 7, v.px - 12 : v.px - 4] = 15
            mut[v.py - 6 : v.py + 7, v.px + 5 : v.px + 13] = 15
        else:
            mut[v.py - 12 : v.py - 4, v.px - 6 : v.px + 7] = 15
            mut[v.py + 5 : v.py + 13, v.px - 6 : v.px + 7] = 15
    else:
        if v.orientation == "H":
            mut[v.py - 6 : v.py + 7, v.px - 12 : v.px - 4] = 255
            mut[v.py - 6 : v.py + 7, v.px + 5 : v.px + 13] = 255
        else:
            mut[v.py - 12 : v.py - 4, v.px - 6 : v.px + 7] = 255
            mut[v.py + 5 : v.py + 13, v.px - 6 : v.px + 7] = 255
    return mut, f"flip_valve_fill:{v.valve_id}"


def _mutate_toggle_junction(arr: np.ndarray, scene: Any) -> tuple[np.ndarray, str] | None:
    mut = arr.copy()
    plain = [c for c in scene.crossings if c.style == "plain_no_dot"]
    if plain:
        c = plain[0]
        # Paint a fake 15x15 solder dot onto a plain non-connecting crossing
        yy, xx = np.ogrid[: mut.shape[0], : mut.shape[1]]
        mask = (xx - c.px) ** 2 + (yy - c.py) ** 2 <= 8 ** 2
        mut[mask] = 15
        return mut, f"add_fake_junction_dot:{c.px},{c.py}"
    juncs = [j for j in scene.junctions if j.degree >= 4]
    if juncs:
        j = juncs[0]
        # Carve out diagonal dot quadrants so 4-way dot mimics plain crossing
        for dx, dy in [(-5, -5), (5, -5), (-5, 5), (5, 5)]:
            mut[j.py + dy - 2 : j.py + dy + 3, j.px + dx - 2 : j.px + dx + 3] = 255
        return mut, f"erase_junction_dot:{j.node_id}"
    return None


def _mutate_flip_check(arr: np.ndarray, scene: Any) -> tuple[np.ndarray, str] | None:
    if not scene.checks:
        return None
    c = scene.checks[0]
    mut = arr.copy()
    patch = mut[c.py - 14 : c.py + 15, c.px - 14 : c.px + 15].copy()
    if c.direction in ("E", "W"):
        mut[c.py - 14 : c.py + 15, c.px - 14 : c.px + 15] = patch[:, ::-1]
    else:
        mut[c.py - 14 : c.py + 15, c.px - 14 : c.px + 15] = patch[::-1, :]
    return mut, f"flip_check_arrow:{c.check_id}"


def _mutate_cut_pipe(arr: np.ndarray, scene: Any) -> tuple[np.ndarray, str] | None:
    for e in scene.edges:
        if len(e.points_px) >= 2 and not e.u.startswith("S-") and not e.v.startswith("T-"):
            p0, p1 = e.points_px[0], e.points_px[1]
            mx, my = (p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2
            # Ensure we don't accidentally hit a symbol
            if any(abs(v.px - mx) < 25 and abs(v.py - my) < 25 for v in scene.valves):
                continue
            mut = arr.copy()
            mut[my - 10 : my + 11, mx - 10 : mx + 11] = 255
            return mut, f"cut_pipe:{e.edge_id}"
    return None


def _mutate_swap_valve_tags(arr: np.ndarray, scene: Any) -> tuple[np.ndarray, str] | None:
    if len(scene.valves) < 2:
        return None
    v1, v2 = scene.valves[0], scene.valves[1]
    mut = arr.copy()
    hw, hh = 22, 9
    p1 = arr[v1.tag_py - hh : v1.tag_py + hh, v1.tag_px - hw : v1.tag_px + hw].copy()
    p2 = arr[v2.tag_py - hh : v2.tag_py + hh, v2.tag_px - hw : v2.tag_px + hw].copy()
    mut[v1.tag_py - hh : v1.tag_py + hh, v1.tag_px - hw : v1.tag_px + hw] = p2
    mut[v2.tag_py - hh : v2.tag_py + hh, v2.tag_px - hw : v2.tag_px + hw] = p1
    return mut, f"swap_tags:{v1.valve_id}<->{v2.valve_id}"


def _mutate_corrupt_lpm(arr: np.ndarray, scene: Any) -> tuple[np.ndarray, str] | None:
    srcs = [u for u in scene.units if u.kind == "source"]
    if not srcs:
        return None
    s = srcs[0]
    mut = arr.copy()
    # Wipe the numeric LPM digits inside the lower-left half of the source box
    mut[s.py + 3 : s.py + 21, s.px - 44 : s.px - 2] = 235
    return mut, f"corrupt_flow_lpm:{s.node_id}"


def run_mutation_selftest(count: int = 30, out_json: str | Path | None = None) -> dict[str, Any]:
    """Run adversarial PNG corruption self-test and return quantitative detection report."""
    mutators = [
        _mutate_flip_valve,
        _mutate_toggle_junction,
        _mutate_flip_check,
        _mutate_cut_pipe,
        _mutate_swap_valve_tags,
        _mutate_corrupt_lpm,
    ]

    total_clean = 0
    clean_agreed = 0
    total_mutations = 0
    mutations_caught = 0
    by_type: dict[str, dict[str, int]] = {}
    missed_details: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        for i in range(count):
            tier = (i % 3) + 1
            skill = SKILLS[i % len(SKILLS)]
            seed = 500 + i * 7
            bundle = generate_task_family_bundle(seed, tier, skill, include_twin=False)[0]
            clean_png = tmp_dir / f"st_{i}.png"
            render_scene(bundle.scene, clean_png)
            total_clean += 1

            clean_ans, clean_pg = solve_from_pixels(clean_png, bundle.skill, bundle.params)
            if clean_ans == bundle.ref_answer:
                clean_agreed += 1
            clean_sig = _graph_signature(clean_pg)

            arr = np.asarray(Image.open(clean_png).convert("RGB"))
            for mut_fn in mutators:
                res = mut_fn(arr, bundle.scene)
                if res is None:
                    continue
                mut_arr, mut_label = res
                mut_kind = mut_label.split(":")[0]
                by_type.setdefault(mut_kind, {"total": 0, "caught": 0})
                by_type[mut_kind]["total"] += 1
                total_mutations += 1

                mut_png = tmp_dir / f"st_{i}_{mut_kind}.png"
                Image.fromarray(mut_arr).save(mut_png, format="PNG")

                caught = False
                try:
                    mut_pg = extract_graph_from_pixels(mut_png)
                    mut_sig = _graph_signature(mut_pg)
                    if mut_sig != clean_sig:
                        caught = True
                    else:
                        mut_ans, _ = solve_from_pixels(mut_png, bundle.skill, bundle.params)
                        if mut_ans != bundle.ref_answer:
                            caught = True
                except Exception:
                    caught = True

                if caught:
                    mutations_caught += 1
                    by_type[mut_kind]["caught"] += 1
                else:
                    missed_details.append({"task": bundle.task_id, "mutation": mut_label})

    report = {
        "clean_tasks": total_clean,
        "clean_witness_agreed": clean_agreed,
        "total_mutations": total_mutations,
        "mutations_caught": mutations_caught,
        "detection_rate": round(mutations_caught / max(1, total_mutations), 4),
        "by_mutation_type": by_type,
        "missed_examples": missed_details[:10],
        "documented_scope": (
            "Detects symbol fill flips, junction dot addition/removal, check-valve reversal, "
            "pipe breaks, valve tag swaps, and flow LPM tampering directly from PNG pixels."
        ),
    }
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PipingFlow mutation self-test.")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--out", type=str, default="evidence/selftest.json")
    args = parser.parse_args()
    rep = run_mutation_selftest(count=args.count, out_json=args.out)
    print(json.dumps(rep, indent=2))
    if rep["clean_witness_agreed"] != rep["clean_tasks"] or rep["mutations_caught"] != rep["total_mutations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
