"""Primary and independent graph solvers for PipingFlow scenes."""

from __future__ import annotations

from collections import deque
from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np

from gen.schema import SceneSpec


def _edge_flow_directions(
    edge_pts: list[list[int]],
    check_dirs: list[str],
) -> tuple[bool, bool]:
    """Return (can_u_to_v, can_v_to_u) given check valve compass directions along edge."""
    if not check_dirs:
        return True, True

    # Determine segment orientation along path from u -> v and v -> u.
    # For our edges, check valves sit on straight segments whose forward direction aligns with u->v or v->u.
    # To avoid any ambiguity, infer from the point-to-point delta vector containing the check valve, OR pass
    # explicit direction relative to edge endpoints. Here we determine segment unit steps along the path.
    dir_vecs = {"E": (1, 0), "W": (-1, 0), "N": (0, -1), "S": (0, 1)}
    seg_dirs: set[tuple[int, int]] = set()
    for a, b in zip(edge_pts[:-1], edge_pts[1:]):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if dx != 0:
            seg_dirs.add((1 if dx > 0 else -1, 0))
        if dy != 0:
            seg_dirs.add((0, 1 if dy > 0 else -1))

    # Each check valve is placed on a segment parallel to one of the edge's segments.
    # Notice an edge with a check valve is constructed so all segments in the edge follow a monotonic
    # sign or we record each check valve's exact aligned segment orientation.
    # Fallback: check whether dir_vec is present in seg_dirs (forward u->v) or -dir_vec (reverse v->u).
    u_to_v = True
    v_to_u = True
    for cd in check_dirs:
        vx, vy = dir_vecs[cd]
        has_fwd = (vx, vy) in seg_dirs
        has_rev = (-vx, -vy) in seg_dirs
        if has_fwd and not has_rev:
            v_to_u = False
        elif has_rev and not has_fwd:
            u_to_v = False
    return u_to_v, v_to_u


def _check_direction_on_edge_at_pos(
    edge_pts_px: list[list[int]],
    chk_px: int,
    chk_py: int,
    chk_dir: str,
) -> tuple[bool, bool]:
    """Determine (allows_u_to_v, allows_v_to_u) by matching check valve position to its exact polyline segment."""
    dir_vecs = {"E": (1, 0), "W": (-1, 0), "N": (0, -1), "S": (0, 1)}
    vx, vy = dir_vecs[chk_dir]
    best_dist = 1e12
    best_seg_dir = (0, 0)
    for a, b in zip(edge_pts_px[:-1], edge_pts_px[1:]):
        ax, ay = a
        bx, by = b
        if ax == bx:
            # Vertical segment
            if min(ay, by) - 2 <= chk_py <= max(ay, by) + 2:
                d = abs(chk_px - ax)
                if d < best_dist:
                    best_dist = d
                    best_seg_dir = (0, 1 if by > ay else -1)
        elif ay == by:
            # Horizontal segment
            if min(ax, bx) - 2 <= chk_px <= max(ax, bx) + 2:
                d = abs(chk_py - ay)
                if d < best_dist:
                    best_dist = d
                    best_seg_dir = (1 if bx > ax else -1, 0)
    if best_seg_dir == (vx, vy):
        return True, False
    if best_seg_dir == (-vx, -vy):
        return False, True
    raise ValueError(f"Check valve at ({chk_px},{chk_py}) dir={chk_dir} does not align with segment {best_seg_dir}")


def build_nx_flow_graph(
    scene: SceneSpec,
    force_closed_valves: set[str] | None = None,
    force_open_valves: set[str] | None = None,
) -> nx.DiGraph:
    """Primary NetworkX directed flow graph constructed from SceneSpec."""
    closed_override = force_closed_valves or set()
    open_override = force_open_valves or set()
    valve_map = {v.valve_id: v for v in scene.valves}
    check_map = {c.check_id: c for c in scene.checks}

    g = nx.DiGraph()
    for u in scene.units:
        g.add_node(u.node_id, kind=u.kind, flow_lpm=u.flow_lpm)
    for j in scene.junctions:
        g.add_node(j.node_id, kind="junction", flow_lpm=0)

    for edge in scene.edges:
        edge_open = True
        for vid in edge.valves:
            v_obj = valve_map[vid]
            is_open = v_obj.is_open
            if vid in closed_override:
                is_open = False
            elif vid in open_override:
                is_open = True
            if not is_open:
                edge_open = False
                break
        if not edge_open:
            continue

        allow_uv = True
        allow_vu = True
        for cid in edge.checks:
            c_obj = check_map[cid]
            c_uv, c_vu = _check_direction_on_edge_at_pos(
                edge.points_px, c_obj.px, c_obj.py, c_obj.direction
            )
            allow_uv = allow_uv and c_uv
            allow_vu = allow_vu and c_vu

        if allow_uv:
            g.add_edge(edge.u, edge.v, edge_id=edge.edge_id, valves=list(edge.valves))
        if allow_vu:
            g.add_edge(edge.v, edge.u, edge_id=edge.edge_id, valves=list(edge.valves))
    return g


def solve_primary(
    scene: SceneSpec,
    skill: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Primary BFS/NetworkX solver returning gold answer, steps, and planted decoy."""
    sinks = sorted(u.node_id for u in scene.units if u.kind == "sink")
    sources = {u.node_id: u for u in scene.units if u.kind == "source"}
    g = build_nx_flow_graph(scene)

    if skill == "reachable_sinks":
        src = params["source_id"]
        visited = _bfs_reachable(g, src)
        reached = sorted(s for s in sinks if s in visited)
        answer = ", ".join(reached) if reached else "NONE"
        # Decoy: ignore valve states or ignore crossings (all-open undirected reachability)
        decoy_vals = _compute_decoys_reachable(scene, src, sinks, true_ans=answer)
        return {
            "answer": answer,
            "steps": {
                "source_id": src,
                "reachable_nodes": sorted(visited),
                "reachable_sinks": reached,
            },
            "decoy_answers": decoy_vals,
        }

    if skill == "cross_contamination":
        src = params["source_id"]
        target = params["target_id"]
        visited = _bfs_reachable(g, src)
        ok = target in visited
        answer = "YES" if ok else "NO"
        decoy_vals = ["NO" if ok else "YES"]
        return {
            "answer": answer,
            "steps": {
                "source_id": src,
                "target_id": target,
                "reachable": ok,
                "path": nx.shortest_path(g, src, target) if ok else [],
            },
            "decoy_answers": decoy_vals,
        }

    if skill == "valve_isolation_min":
        src = params["source_id"]
        target = params["target_id"]
        protect = params.get("protect_id")
        if target not in _bfs_reachable(g, src):
            return {
                "answer": "ALREADY_ISOLATED",
                "steps": {"source_id": src, "target_id": target, "min_cuts": [["ALREADY_ISOLATED"]]},
                "decoy_answers": [],
            }
        open_valves = sorted(v.valve_id for v in scene.valves if v.is_open)
        min_cuts: list[list[str]] = []
        for k in range(1, min(4, len(open_valves) + 1)):
            found_k: list[list[str]] = []
            for combo in combinations(open_valves, k):
                g_cut = build_nx_flow_graph(scene, force_closed_valves=set(combo))
                vis = _bfs_reachable(g_cut, src)
                if target not in vis:
                    if protect is None or protect in vis:
                        found_k.append(sorted(combo))
            if found_k:
                min_cuts = found_k
                break
        if len(min_cuts) != 1:
            raise ValueError(f"Non-unique or unachievable min cut ({len(min_cuts)} solutions)")
        best = min_cuts[0]
        answer = ", ".join(best)
        return {
            "answer": answer,
            "steps": {
                "source_id": src,
                "target_id": target,
                "protect_id": protect,
                "min_cut_size": len(best),
                "min_cuts": min_cuts,
            },
            "decoy_answers": _compute_decoys_isolation(scene, src, target, best),
        }

    if skill == "fault_impact_flow":
        fault_valves = set(params["fault_valves"])
        target = params["target_id"]
        g_fault = build_nx_flow_graph(scene, force_closed_valves=fault_valves)
        total_flow = 0
        per_source: dict[str, dict[str, Any]] = {}
        for sid, s_node in sorted(sources.items()):
            vis = _bfs_reachable(g_fault, sid)
            reached_sinks = sorted(s for s in sinks if s in vis)
            if reached_sinks and target in reached_sinks:
                if s_node.flow_lpm % len(reached_sinks) != 0:
                    raise ValueError(
                        f"Non-integer flow split for {sid}: {s_node.flow_lpm} / {len(reached_sinks)}"
                    )
                share = s_node.flow_lpm // len(reached_sinks)
            else:
                share = 0
            total_flow += share
            per_source[sid] = {
                "nominal_lpm": s_node.flow_lpm,
                "reached_sinks_after_fault": reached_sinks,
                "share_to_target": share,
            }

        # Baseline flow without the fault (planted decoy if model forgets to close fault_valves)
        baseline_flow = 0
        for sid, s_node in sorted(sources.items()):
            vis0 = _bfs_reachable(g, sid)
            rs0 = sorted(s for s in sinks if s in vis0)
            if rs0 and target in rs0 and s_node.flow_lpm % len(rs0) == 0:
                baseline_flow += s_node.flow_lpm // len(rs0)
        decoys = [str(baseline_flow)] if baseline_flow != total_flow else []
        return {
            "answer": str(total_flow),
            "steps": {
                "fault_valves": sorted(fault_valves),
                "target_id": target,
                "per_source": per_source,
                "baseline_flow_no_fault": baseline_flow,
            },
            "decoy_answers": decoys,
        }

    if skill == "single_point_bottleneck":
        src = params["source_id"]
        target = params["target_id"]
        candidates = list(params["candidate_valves"])
        if target not in _bfs_reachable(g, src):
            raise ValueError("Target not initially reachable for single_point_bottleneck")
        killers: list[str] = []
        for vid in candidates:
            g_cut = build_nx_flow_graph(scene, force_closed_valves={vid})
            if target not in _bfs_reachable(g_cut, src):
                killers.append(vid)
        if len(killers) > 1:
            raise ValueError(f"Ambiguous bottleneck candidates: {killers}")
        answer = killers[0] if len(killers) == 1 else "NONE"
        decoys = [v for v in candidates if v != answer]
        return {
            "answer": answer,
            "steps": {
                "source_id": src,
                "target_id": target,
                "candidates": candidates,
                "blocking_valves": killers,
            },
            "decoy_answers": decoys,
        }

    raise ValueError(f"Unknown skill: {skill}")


def _bfs_reachable(g: nx.DiGraph, start: str) -> set[str]:
    if start not in g:
        return set()
    seen: set[str] = {start}
    q: deque[str] = deque([start])
    while q:
        cur = q.popleft()
        for nxt in g.successors(cur):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen


def _compute_decoys_reachable(scene: SceneSpec, src: str, sinks: list[str], true_ans: str = "") -> list[str]:
    # Decoy 1: treat ALL valves as open (ignoring closed bowties)
    g_all_open = build_nx_flow_graph(
        scene, force_open_valves={v.valve_id for v in scene.valves}
    )
    r_open = sorted(s for s in sinks if s in _bfs_reachable(g_all_open, src))
    s_open = ", ".join(r_open) if r_open else "NONE"
    return [s_open] if s_open != true_ans else []


def _compute_decoys_isolation(
    scene: SceneSpec, src: str, target: str, true_cut: list[str]
) -> list[str]:
    # Non-minimal or bypass-ignoring single valve near target
    g = build_nx_flow_graph(scene)
    decoys: list[str] = []
    for e in scene.edges:
        if (e.u == target or e.v == target) and e.valves:
            for vid in e.valves:
                if vid not in true_cut:
                    decoys.append(vid)
    return sorted(set(decoys))


def solve_independent(
    data_dict: dict[str, Any],
    skill: str,
    params: dict[str, Any],
) -> str:
    """Completely independent second solver using Boolean adjacency-matrix closure (NumPy) over JSON."""
    units = data_dict["units"]
    junctions = data_dict["junctions"]
    edges = data_dict["edges"]
    valves = {v["valve_id"]: v for v in data_dict["valves"]}
    checks = {c["check_id"]: c for c in data_dict["checks"]}

    node_ids = [u["node_id"] for u in units] + [j["node_id"] for j in junctions]
    idx = {nid: i for i, nid in enumerate(node_ids)}
    sinks = sorted(u["node_id"] for u in units if u["kind"] == "sink")
    sources = {u["node_id"]: int(u["flow_lpm"]) for u in units if u["kind"] == "source"}

    def reach_matrix(extra_closed: set[str] | None = None) -> np.ndarray:
        closed_set = extra_closed or set()
        n = len(node_ids)
        adj = np.eye(n, dtype=bool)
        for e in edges:
            blocked = any((not valves[vid]["is_open"]) or (vid in closed_set) for vid in e["valves"])
            if blocked:
                continue
            allow_uv = True
            allow_vu = True
            for cid in e["checks"]:
                c = checks[cid]
                c_uv, c_vu = _check_direction_on_edge_at_pos(
                    e["points_px"], c["px"], c["py"], c["direction"]
                )
                allow_uv &= c_uv
                allow_vu &= c_vu
            iu, iv = idx[e["u"]], idx[e["v"]]
            if allow_uv:
                adj[iu, iv] = True
            if allow_vu:
                adj[iv, iu] = True

        # Warshall transitive closure via repeated boolean matrix squaring
        power = adj.copy()
        step = 1
        while step < n:
            power = power @ power
            step *= 2
        return power

    if skill == "reachable_sinks":
        mat = reach_matrix()
        si = idx[params["source_id"]]
        reached = sorted(s for s in sinks if mat[si, idx[s]])
        return ", ".join(reached) if reached else "NONE"

    if skill == "cross_contamination":
        mat = reach_matrix()
        return "YES" if mat[idx[params["source_id"]], idx[params["target_id"]]] else "NO"

    if skill == "valve_isolation_min":
        mat0 = reach_matrix()
        si = idx[params["source_id"]]
        ti = idx[params["target_id"]]
        if not mat0[si, ti]:
            return "ALREADY_ISOLATED"
        protect = params.get("protect_id")
        open_v = sorted(vid for vid, v in valves.items() if v["is_open"])
        for k in range(1, min(4, len(open_v) + 1)):
            hits: list[list[str]] = []
            for combo in combinations(open_v, k):
                mat = reach_matrix(set(combo))
                if not mat[si, ti]:
                    if protect is None or mat[si, idx[protect]]:
                        hits.append(sorted(combo))
            if hits:
                if len(hits) != 1:
                    raise ValueError("Independent solver detected non-unique min cut")
                return ", ".join(hits[0])
        raise ValueError("Independent solver could not find isolation cut")

    if skill == "fault_impact_flow":
        mat = reach_matrix(set(params["fault_valves"]))
        ti = idx[params["target_id"]]
        total = 0
        for sid, lpm in sorted(sources.items()):
            si = idx[sid]
            rs = [s for s in sinks if mat[si, idx[s]]]
            if rs and mat[si, ti]:
                total += lpm // len(rs)
        return str(total)

    if skill == "single_point_bottleneck":
        si = idx[params["source_id"]]
        ti = idx[params["target_id"]]
        hits = []
        for vid in params["candidate_valves"]:
            mat = reach_matrix({vid})
            if not mat[si, ti]:
                hits.append(vid)
        if len(hits) > 1:
            raise ValueError("Independent solver found multiple bottleneck valves")
        return hits[0] if len(hits) == 1 else "NONE"

    raise ValueError(f"Unknown skill: {skill}")
