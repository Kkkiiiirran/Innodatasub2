"""Deterministic orthogonal P&ID topology generator, question builder, twins, and nuisance specs."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

from gen.schema import (
    ANSWER_TYPES,
    DIFFICULTY_PROFILES,
    CheckValveSymbol,
    CrossingSpec,
    JunctionNode,
    PipeEdge,
    SceneSpec,
    UnitNode,
    ValveSymbol,
)
from gen.solver import solve_independent, solve_primary


GRID_X0 = 150
GRID_Y0 = 190
CELL_W = 110
CELL_H = 125
MAX_GX = 12
MAX_GY = 6


def grid_to_px(gx: int, gy: int) -> tuple[int, int]:
    return GRID_X0 + gx * CELL_W, GRID_Y0 + gy * CELL_H


@dataclass
class TaskBundle:
    task_id: str
    seed: int
    tier: int
    skill: str
    question: str
    answer_type: str
    ref_answer: str
    params: dict[str, Any]
    steps: dict[str, Any]
    decoy_answers: list[str]
    scene: SceneSpec
    variant: str  # "base" | "twin" | "nuisance_theme" | "nuisance_border" | "nuisance_jpeg"
    twin_group: str
    nuisance_kind: str | None = None


def _manhattan_route(
    start: tuple[int, int],
    goal: tuple[int, int],
    occupied_h: set[tuple[int, int]],
    occupied_v: set[tuple[int, int]],
    blocked_nodes: set[tuple[int, int]],
    active_nodes: set[tuple[int, int]],
    rng: random.Random,
    prefer_crossing: bool = True,
) -> list[tuple[int, int]] | None:
    """Find an edge-disjoint orthogonal path on [1..11] x [0..6] that never turns on other edges."""
    # State is (gx, gy, last_dir) where last_dir in {"H", "V", None}
    # If passing through an occupied vertex that is NOT start/goal, must continue straight
    # (never collide/turn at an occupied vertex) and must not cross a blocked_nodes junction/unit!
    from collections import deque

    # Precompute which grid vertices already have H-pass or V-pass
    h_vertices: set[tuple[int, int]] = set()
    for x, y in occupied_h:
        h_vertices.add((x, y))
        h_vertices.add((x + 1, y))
    v_vertices: set[tuple[int, int]] = set()
    for x, y in occupied_v:
        v_vertices.add((x, y))
        v_vertices.add((x, y + 1))

    # Do not route through any vertex that is a unit/junction endpoint unless it is start or goal.
    forbidden_pass = active_nodes - {start, goal}

    queue: deque[tuple[int, int, str | None, list[tuple[int, int]]]] = deque()
    queue.append((start[0], start[1], None, [start]))
    best_cost: dict[tuple[int, int, str | None], tuple[int, int]] = {(start[0], start[1], None): (0, 0)}

    candidates: list[tuple[tuple[int, int], list[tuple[int, int]]]] = []
    dirs = [(1, 0, "H"), (-1, 0, "H"), (0, 1, "V"), (0, -1, "V")]

    # Use Dijkstra-like priority queue to favor clean paths with controlled crossings
    import heapq

    pq: list[tuple[int, int, int, int, str | None, list[tuple[int, int]]]] = []
    tie = 0
    heapq.heappush(pq, (0, tie, start[0], start[1], None, [start]))

    while pq:
        cost, _, cx, cy, last_d, path = heapq.heappop(pq)
        if (cx, cy) == goal:
            candidates.append(((cost, len(path)), path))
            if len(candidates) >= 8:
                break
            continue

        if cost > best_cost.get((cx, cy, last_d), (999999, 0))[0]:
            continue

        for dx, dy, d_axis in dirs:
            nx, ny = cx + dx, cy + dy
            if not (1 <= nx <= MAX_GX - 1 and 0 <= ny <= MAX_GY):
                continue
            if (nx, ny) in path:
                continue
            if (nx, ny) in blocked_nodes and (nx, ny) != goal:
                continue
            if (nx, ny) in forbidden_pass and (nx, ny) != goal:
                continue

            # Check segment occupancy
            if d_axis == "H":
                seg = (min(cx, nx), cy)
                if seg in occupied_h:
                    continue
            else:
                seg = (cx, min(cy, ny))
                if seg in occupied_v:
                    continue

            # If (cx, cy) is NOT start, check crossing/bend rules at (cx, cy):
            # If turning (last_d != d_axis), (cx, cy) must be completely free of other edges!
            if (cx, cy) != start and last_d is not None and last_d != d_axis:
                if (cx, cy) in h_vertices or (cx, cy) in v_vertices:
                    continue

            # If entering (nx, ny) != goal:
            # - If (nx, ny) already has an edge on the SAME axis, we cannot touch/pass it!
            # - If (nx, ny) already has an edge on the ORTHOGONAL axis, we CAN cross straight through!
            if (nx, ny) != goal:
                if d_axis == "H" and (nx, ny) in h_vertices:
                    continue
                if d_axis == "V" and (nx, ny) in v_vertices:
                    continue

            # If entering goal, check that goal won't collide with same-axis incident segment unless allowed
            # (Junctions allow up to 4 arms as long as segments don't overlap, already ensured by seg check)
            step_cost = 10
            if last_d is not None and last_d != d_axis:
                step_cost += 4  # slight bend penalty
            # Crossing bonus or penalty
            is_cross = (
                (nx, ny) != goal
                and ((d_axis == "H" and (nx, ny) in v_vertices) or (d_axis == "V" and (nx, ny) in h_vertices))
            )
            if is_cross:
                step_cost += -3 if prefer_crossing else 12
            step_cost += rng.randint(0, 2)

            ncost = cost + step_cost
            state = (nx, ny, d_axis)
            if ncost < best_cost.get(state, (999999, 0))[0]:
                best_cost[state] = (ncost, len(path) + 1)
                tie += 1
                heapq.heappush(pq, (ncost, tie, nx, ny, d_axis, path + [(nx, ny)]))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _simplify_grid_polyline(pts: list[tuple[int, int]]) -> list[list[int]]:
    if len(pts) <= 2:
        return [[x, y] for x, y in pts]
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        px, py = out[-1]
        cx, cy = pts[i]
        nx, ny = pts[i + 1]
        if (px == cx == nx) or (py == cy == ny):
            continue
        out.append((cx, cy))
    out.append(pts[-1])
    return [[x, y] for x, y in out]


def _choose_tag_slot(
    sym_px: int,
    sym_py: int,
    orientation: str,
    used_tag_boxes: list[tuple[int, int, int, int]],
    occupied_h: set[tuple[int, int]],
    occupied_v: set[tuple[int, int]],
) -> tuple[int, int] | None:
    """Find a pipe-free, collision-free center (tag_px, tag_py) for a 54x22 tag pill."""
    # Tag box half-size + margin: half_w=29, half_h=13
    if orientation == "H":
        offsets = [(0, -30), (0, 30), (0, -40), (0, 40)]
    else:
        offsets = [(42, 0), (-42, 0), (48, 0), (-48, 0)]

    for dx, dy in offsets:
        tx = sym_px + dx
        ty = sym_py + dy
        x0, y0, x1, y1 = tx - 30, ty - 14, tx + 30, ty + 14
        if x0 < 75 or x1 > 1525 or y0 < 130 or y1 > 1035:
            continue
        # Check overlap with previously placed tag boxes
        overlap = False
        for ux0, uy0, ux1, uy1 in used_tag_boxes:
            if not (x1 + 6 < ux0 or x0 - 6 > ux1 or y1 + 6 < uy0 or y0 - 6 > uy1):
                overlap = True
                break
        if overlap:
            continue
        # Check whether any occupied pipe segment passes through [x0-4..x1+4, y0-4..y1+4]
        hits_pipe = False
        for gx, gy in occupied_h:
            px0, py0 = grid_to_px(gx, gy)
            px1, _ = grid_to_px(gx + 1, gy)
            if (y0 - 5 <= py0 <= y1 + 5) and not (x1 + 5 < px0 or x0 - 5 > px1):
                hits_pipe = True
                break
        if hits_pipe:
            continue
        for gx, gy in occupied_v:
            px0, py0 = grid_to_px(gx, gy)
            _, py1 = grid_to_px(gx, gy + 1)
            if (x0 - 5 <= px0 <= x1 + 5) and not (y1 + 5 < py0 or y0 - 5 > py1):
                hits_pipe = True
                break
        if hits_pipe:
            continue
        used_tag_boxes.append((x0, y0, x1, y1))
        return tx, ty
    return None


def sample_base_scene(seed: int, tier: int, skill: str) -> SceneSpec:
    """Build a realistic, guaranteed-clean orthogonal P&ID SceneSpec for a given seed/tier/skill."""
    prof = DIFFICULTY_PROFILES[tier]
    max_attempts = 60

    for attempt in range(max_attempts):
        rng = random.Random(seed * 1009 + attempt * 37 + tier * 13)
        n_src = prof["num_sources"]
        n_sink = prof["num_sinks"]

        src_rows_pool = [1, 3, 5] if n_src == 3 else rng.sample([1, 3, 5], n_src)
        src_rows = sorted(src_rows_pool)
        if n_sink == 3:
            sink_rows = [1, 3, 5]
        elif n_sink == 4:
            sink_rows = [0, 2, 4, 6]
        else:
            sink_rows = sorted(rng.sample(range(0, 7), n_sink))

        # Flow values chosen to divide cleanly by 1, 2, 3, 4 (multiples of 12, e.g. 120, 144, 180, 240)
        flow_choices = [120, 144, 168, 180, 192, 216, 240]

        units: list[UnitNode] = []
        for idx, gy in enumerate(src_rows, start=1):
            px, py = grid_to_px(0, gy)
            units.append(
                UnitNode(
                    node_id=f"S-{idx}",
                    kind="source",
                    gx=0,
                    gy=gy,
                    px=px,
                    py=py,
                    width=104,
                    height=56,
                    flow_lpm=rng.choice(flow_choices),
                    stream_color_idx=idx - 1,
                )
            )
        for idx, gy in enumerate(sink_rows, start=1):
            px, py = grid_to_px(MAX_GX, gy)
            units.append(
                UnitNode(
                    node_id=f"T-{idx}",
                    kind="sink",
                    gx=MAX_GX,
                    gy=gy,
                    px=px,
                    py=py,
                    width=96,
                    height=52,
                    flow_lpm=0,
                    stream_color_idx=0,
                )
            )

        # Place entry anchor junctions at gx=1 for sources and gx=11 for sinks,
        # plus interior junctions across columns 3, 5, 7, 9
        junctions: list[JunctionNode] = []
        j_counter = 1
        src_entry: dict[str, str] = {}
        sink_entry: dict[str, str] = {}

        occupied_h: set[tuple[int, int]] = set()
        occupied_v: set[tuple[int, int]] = set()
        active_nodes: set[tuple[int, int]] = set()
        node_grid: dict[str, tuple[int, int]] = {}

        for u in units:
            if u.kind == "source":
                jx, jy = 1, u.gy
                jid = f"J-{j_counter}"
                j_counter += 1
                px, py = grid_to_px(jx, jy)
                junctions.append(JunctionNode(node_id=jid, gx=jx, gy=jy, px=px, py=py))
                src_entry[u.node_id] = jid
                active_nodes.add((jx, jy))
                node_grid[jid] = (jx, jy)
                occupied_h.add((0, u.gy))
            else:
                jx, jy = MAX_GX - 1, u.gy
                jid = f"J-{j_counter}"
                j_counter += 1
                px, py = grid_to_px(jx, jy)
                junctions.append(JunctionNode(node_id=jid, gx=jx, gy=jy, px=px, py=py))
                sink_entry[u.node_id] = jid
                active_nodes.add((jx, jy))
                node_grid[jid] = (jx, jy)
                occupied_h.add((MAX_GX - 1, u.gy))

        # Interior hubs
        mid_cols = [3, 5, 7, 9]
        mid_jids: list[str] = []
        n_mid = prof["num_mid"] + 2
        chosen_mid_coords: list[tuple[int, int]] = []
        pool_coords = [(c, r) for c in mid_cols for r in [1, 2, 3, 4, 5]]
        rng.shuffle(pool_coords)
        for c, r in pool_coords:
            # Keep Manhattan spacing >= 2 between interior junctions so pipes have room for valves
            if all(abs(c - oc) + abs(r - orow) >= 3 for oc, orow in chosen_mid_coords):
                chosen_mid_coords.append((c, r))
                if len(chosen_mid_coords) >= n_mid:
                    break
        chosen_mid_coords.sort()
        for c, r in chosen_mid_coords:
            jid = f"J-{j_counter}"
            j_counter += 1
            px, py = grid_to_px(c, r)
            junctions.append(JunctionNode(node_id=jid, gx=c, gy=r, px=px, py=py))
            mid_jids.append(jid)
            active_nodes.add((c, r))
            node_grid[jid] = (c, r)

        # Build logical edges connecting Sources -> entry junctions, entry -> mid -> entry -> Sinks
        # + deliberate cross-overs and bypass loops!
        logical_pairs: list[tuple[str, str, int]] = []  # (u, v, stream_idx)
        edges: list[PipeEdge] = []
        e_counter = 1

        # Fixed stem edges from sources to their entry junctions (no valves on stem 0->1)
        for u in units:
            if u.kind == "source":
                ep = src_entry[u.node_id]
                gx0, gy0 = u.gx, u.gy
                gx1, gy1 = node_grid[ep]
                px0, py0 = grid_to_px(gx0, gy0)
                px1, py1 = grid_to_px(gx1, gy1)
                edges.append(
                    PipeEdge(
                        edge_id=f"E-{e_counter}",
                        u=u.node_id,
                        v=ep,
                        points_grid=[[gx0, gy0], [gx1, gy1]],
                        points_px=[[px0, py0], [px1, py1]],
                        stream_idx=u.stream_color_idx,
                    )
                )
                e_counter += 1
            else:
                ep = sink_entry[u.node_id]
                gx0, gy0 = node_grid[ep]
                gx1, gy1 = u.gx, u.gy
                px0, py0 = grid_to_px(gx0, gy0)
                px1, py1 = grid_to_px(gx1, gy1)
                edges.append(
                    PipeEdge(
                        edge_id=f"E-{e_counter}",
                        u=ep,
                        v=u.node_id,
                        points_grid=[[gx0, gy0], [gx1, gy1]],
                        points_px=[[px0, py0], [px1, py1]],
                        stream_idx=0,
                    )
                )
                e_counter += 1

        # Create cross-over pairings between left entries and mid junctions, mid to mid, and mid to sink entries
        src_jids = [src_entry[u.node_id] for u in units if u.kind == "source"]
        sink_jids = [sink_entry[u.node_id] for u in units if u.kind == "sink"]

        # Sort mid_jids by gx
        left_mids = [jid for jid in mid_jids if node_grid[jid][0] <= 5] or mid_jids[:2]
        right_mids = [jid for jid in mid_jids if node_grid[jid][0] >= 7] or mid_jids[-2:]

        # Connect each source entry to 2 distinct mid junctions (often crossing rows!)
        for s_idx, sj in enumerate(src_jids):
            targets = list(left_mids)
            # Bias cross-row connections to induce orthogonal crossings
            targets.sort(key=lambda jid: -abs(node_grid[jid][1] - node_grid[sj][1]))
            for mj in targets[:2]:
                logical_pairs.append((sj, mj, s_idx))

        # Connect left_mids to right_mids (forming parallel & crossing trunks)
        for i, lm in enumerate(left_mids):
            rm_sorted = sorted(
                right_mids,
                key=lambda jid: -abs(node_grid[jid][1] - node_grid[lm][1]),
            )
            for rm in rm_sorted[:2]:
                if lm != rm:
                    logical_pairs.append((lm, rm, i % max(1, n_src)))

        # Cross-connect within right_mids for bypass loops
        if len(right_mids) >= 2:
            for a, b in zip(right_mids[:-1], right_mids[1:]):
                logical_pairs.append((a, b, 0))
        if len(left_mids) >= 2:
            logical_pairs.append((left_mids[0], left_mids[-1], 1 % max(1, n_src)))

        # Connect right_mids to sink entries (including cross-row connections)
        for t_idx, tj in enumerate(sink_jids):
            cands = sorted(
                right_mids,
                key=lambda jid: abs(node_grid[jid][1] - node_grid[tj][1]) + rng.randint(0, 2),
            )
            # Connect top & crossed feeds to sink
            logical_pairs.append((cands[0], tj, t_idx % max(1, n_src)))
            if len(cands) > 1 and (t_idx % 2 == 0 or tier >= 2):
                logical_pairs.append((cands[-1], tj, (t_idx + 1) % max(1, n_src)))

        # Deduplicate unordered pairs while preserving order
        seen_pairs: set[tuple[str, str]] = set()
        routed_edges: list[PipeEdge] = []
        failed_route = False
        for u_id, v_id, s_idx in logical_pairs:
            key = tuple(sorted((u_id, v_id)))
            if key in seen_pairs or u_id == v_id:
                continue
            seen_pairs.add(key)
            path = _manhattan_route(
                start=node_grid[u_id],
                goal=node_grid[v_id],
                occupied_h=occupied_h,
                occupied_v=occupied_v,
                blocked_nodes=set(),
                active_nodes=active_nodes,
                rng=rng,
                prefer_crossing=True,
            )
            if path is None:
                continue
            # Commit segments
            for (ax, ay), (bx, by) in zip(path[:-1], path[1:]):
                if ax == bx:
                    occupied_v.add((ax, min(ay, by)))
                else:
                    occupied_h.add((min(ax, bx), ay))
            simple_g = _simplify_grid_polyline(path)
            simple_px = [list(grid_to_px(gx, gy)) for gx, gy in simple_g]
            routed_edges.append(
                PipeEdge(
                    edge_id=f"E-{e_counter}",
                    u=u_id,
                    v=v_id,
                    points_grid=simple_g,
                    points_px=simple_px,
                    stream_idx=s_idx,
                )
            )
            e_counter += 1

        if len(routed_edges) < 5:
            continue

        # Identify crossings cleanly: vertices where BOTH an occupied_h passes straight through
        # AND an occupied_v passes straight through (and vertex is NOT in active_nodes!)
        crossings: list[CrossingSpec] = []
        for gx in range(1, MAX_GX):
            for gy in range(0, MAX_GY + 1):
                if (gx, gy) in active_nodes:
                    continue
                has_h_left = (gx - 1, gy) in occupied_h
                has_h_right = (gx, gy) in occupied_h
                has_v_up = (gx, gy - 1) in occupied_v
                has_v_down = (gx, gy) in occupied_v
                if has_h_left and has_h_right and has_v_up and has_v_down:
                    # Find which routed edges own H and V here
                    h_eid = _find_edge_at_seg(routed_edges, (gx, gy), "H")
                    v_eid = _find_edge_at_seg(routed_edges, (gx, gy), "V")
                    if h_eid and v_eid:
                        px, py = grid_to_px(gx, gy)
                        crossings.append(
                            CrossingSpec(
                                gx=gx,
                                gy=gy,
                                px=px,
                                py=py,
                                horiz_edge_id=h_eid,
                                vert_edge_id=v_eid,
                                style=prof["crossing_style"],
                            )
                        )

        if len(crossings) < prof["min_crossings"]:
            continue

        # Prune any dead-end interior junctions (degree <= 1) and their dangling edges iteratively
        all_edges = edges + routed_edges
        unit_ids = {u.node_id for u in units}
        while True:
            deg_tmp: dict[str, int] = {j.node_id: 0 for j in junctions}
            for e in all_edges:
                if e.u in deg_tmp:
                    deg_tmp[e.u] += 1
                if e.v in deg_tmp:
                    deg_tmp[e.v] += 1
            dead = {jid for jid, d in deg_tmp.items() if d <= 1}
            if not dead:
                break
            junctions = [j for j in junctions if j.node_id not in dead]
            all_edges = [e for e in all_edges if e.u not in dead and e.v not in dead]
            routed_edges = [e for e in routed_edges if e.u not in dead and e.v not in dead]

        # Re-filter crossings against surviving routed_edges so pruned edges never linger in SceneSpec.crossings
        live_routed_ids = {e.edge_id for e in routed_edges}
        crossings = [
            c for c in crossings
            if c.horiz_edge_id in live_routed_ids and c.vert_edge_id in live_routed_ids
        ]
        if len(crossings) < prof["min_crossings"]:
            continue

        # Ensure every source and sink still has an attached stem edge
        connected_units = {e.u for e in all_edges} | {e.v for e in all_edges}
        if not unit_ids.issubset(connected_units):
            continue
        active_junctions = _prune_junctions(junctions, all_edges)

        # Place valves and check valves on unit segments of routed_edges (interior 1 <= gx <= 11)
        # Every unit segment has midpoint strictly clear of all crossings/junctions!
        candidate_slots: list[tuple[PipeEdge, int, int, str, str]] = []
        for edge in routed_edges:
            # Find unit grid segments along edge.points_grid
            gpts = edge.points_grid
            for i in range(len(gpts) - 1):
                ax, ay = gpts[i]
                bx, by = gpts[i + 1]
                if ax == bx:
                    step = 1 if by > ay else -1
                    for y in range(ay, by, step):
                        ny = y + step
                        p1 = grid_to_px(ax, y)
                        p2 = grid_to_px(ax, ny)
                        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                        seg_dir = "S" if step > 0 else "N"
                        candidate_slots.append((edge, mx, my, "V", seg_dir))
                else:
                    step = 1 if bx > ax else -1
                    for x in range(ax, bx, step):
                        nx = x + step
                        p1 = grid_to_px(x, ay)
                        p2 = grid_to_px(nx, ay)
                        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                        seg_dir = "E" if step > 0 else "W"
                        candidate_slots.append((edge, mx, my, "H", seg_dir))

        # Place at most 1 valve per routed edge (prevents redundant series cuts) and at most 1 check valve per edge
        rng.shuffle(candidate_slots)
        used_tag_boxes: list[tuple[int, int, int, int]] = []
        used_slot_coords: set[tuple[int, int]] = set()
        valves: list[ValveSymbol] = []
        checks: list[CheckValveSymbol] = []

        target_valves = min(len(routed_edges), rng.randint(prof["min_valves"], prof["max_valves"]))
        target_checks = rng.randint(prof["min_checks"], prof["max_checks"])

        # First place valves across distinct routed edges (at most 1 valve per edge)
        v_idx = 1
        for edge, mx, my, ori, seg_dir in candidate_slots:
            if len(valves) >= target_valves:
                break
            if (mx, my) in used_slot_coords:
                continue
            if edge.valves:
                continue
            tag_pos = _choose_tag_slot(mx, my, ori, used_tag_boxes, occupied_h, occupied_v)
            if tag_pos is None:
                continue
            vid = f"V-{v_idx:02d}"
            v_idx += 1
            # Roughly 68% open valves so paths stay active and cuts exist
            is_open = rng.random() < 0.68
            valves.append(
                ValveSymbol(
                    valve_id=vid,
                    edge_id=edge.edge_id,
                    is_open=is_open,
                    px=mx,
                    py=my,
                    orientation=ori,
                    tag_px=tag_pos[0],
                    tag_py=tag_pos[1],
                )
            )
            edge.valves.append(vid)
            used_slot_coords.add((mx, my))

        # Next place check valves on edges without an existing check valve
        c_idx = 1
        opp_dir = {"E": "W", "W": "E", "N": "S", "S": "N"}
        for edge, mx, my, ori, seg_dir in candidate_slots:
            if len(checks) >= target_checks:
                break
            if (mx, my) in used_slot_coords:
                continue
            if edge.checks:
                continue
            tag_pos = _choose_tag_slot(mx, my, ori, used_tag_boxes, occupied_h, occupied_v)
            if tag_pos is None:
                continue
            cid = f"CK-{c_idx}"
            c_idx += 1
            # 80% forward along u->v, 20% reverse (blocking forward flow!)
            cdir = seg_dir if rng.random() < 0.80 else opp_dir[seg_dir]
            checks.append(
                CheckValveSymbol(
                    check_id=cid,
                    edge_id=edge.edge_id,
                    direction=cdir,
                    px=mx,
                    py=my,
                    tag_px=tag_pos[0],
                    tag_py=tag_pos[1],
                )
            )
            edge.checks.append(cid)
            used_slot_coords.add((mx, my))

        if len(valves) < min(prof["min_valves"], max(4, len(routed_edges) - 1)) or len(checks) < prof["min_checks"]:
            continue

        # Update junction degrees accurately (strictly counting edges touching each junction)
        deg_map: dict[str, int] = {j.node_id: 0 for j in active_junctions}
        for e in all_edges:
            if e.u in deg_map:
                deg_map[e.u] += 1
            if e.v in deg_map:
                deg_map[e.v] += 1
        final_junctions = [
            JunctionNode(
                node_id=j.node_id,
                gx=j.gx,
                gy=j.gy,
                px=j.px,
                py=j.py,
                degree=deg_map[j.node_id],
            )
            for j in active_junctions
            if deg_map[j.node_id] >= 2
        ]

        # Note: if a junction has degree 2 where pipes form a corner OR straight merge,
        # only mark junctions with degree >= 3 as solder-dot junctions, OR simplify degree-2 nodes?
        # Wait: every junction node IS explicitly drawn as a solder dot ONLY if degree >= 3!
        # Let's require every remaining junction to have degree >= 3 (otherwise merge/ignore).
        # Let's check: our entry junctions connect Source stem (1) + 2 branches (2) = degree 3!
        # Sink entry junctions with 1 inlet + 1 branch would have degree 2 (pure elbow/straight!).
        # That's super clean: draw a solder dot on EVERY JunctionNode with degree >= 3,
        # and make sure degree-2 nodes don't draw misleading solder dots (they are continuous elbows/pipes)!
        return SceneSpec(
            scene_id=f"pf_s{seed}_t{tier}_{skill}",
            seed=seed,
            tier=tier,
            sheet_code=f"PFD-{seed:04d}",
            crossing_style=prof["crossing_style"],
            pipe_palette=prof["pipe_palette"],
            theme="industrial_light",
            units=units,
            junctions=final_junctions,
            edges=all_edges,
            valves=valves,
            checks=checks,
            crossings=crossings[: prof["max_crossings"] + 8],
            grid_origin_px=[GRID_X0, GRID_Y0],
            cell_w=CELL_W,
            cell_h=CELL_H,
        )

    raise RuntimeError(f"Failed to sample clean P&ID scene for seed={seed}, tier={tier}, skill={skill}")


def _find_edge_at_seg(edges: list[PipeEdge], vertex: tuple[int, int], axis: str) -> str | None:
    vx, vy = vertex
    for e in edges:
        pts = e.points_grid
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            if axis == "H" and ay == by == vy and min(ax, bx) < vx < max(ax, bx):
                return e.edge_id
            if axis == "V" and ax == bx == vx and min(ay, by) < vy < max(ay, by):
                return e.edge_id
    return None


def _prune_junctions(junctions: list[JunctionNode], edges: list[PipeEdge]) -> list[JunctionNode]:
    used = {e.u for e in edges} | {e.v for e in edges}
    return [j for j in junctions if j.node_id in used]


def build_question_text(skill: str, params: dict[str, Any]) -> str:
    fmt_tail = " End your response with one final line exactly in the form: FINAL ANSWER: <value>"
    if skill == "reachable_sinks":
        src = params["source_id"]
        return (
            f"Trace continuous fluid flow starting from feed header {src}. "
            "Fluid passes only through OPEN (hollow white) valves and in the arrow direction of check valves (CK). "
            "Intersecting pipes connect ONLY where a solid circular junction dot is drawn; lines crossing without a dot (or via a bridge arc) do not mix. "
            "Which downstream tanks receive continuous flow from "
            f"{src}? List the tank IDs comma-separated in alphabetical order (e.g. FINAL ANSWER: T-8, T-9), or NONE if no tank is reached."
            + fmt_tail
        )
    if skill == "cross_contamination":
        src = params["source_id"]
        tgt = params["target_id"]
        return (
            f"Under the valve and check-valve states shown in this P&ID schematic, can chemical feed from {src} reach tank {tgt}? "
            "Fluid flows only through OPEN (hollow white) valves and in the forward direction of check valves (CK); intersecting pipes connect ONLY at solid circular junction dots. "
            "Answer YES or NO (e.g. FINAL ANSWER: YES)."
            + fmt_tail
        )
    if skill == "valve_isolation_min":
        src = params["source_id"]
        tgt = params["target_id"]
        prot = params.get("protect_id")
        prot_clause = (
            f" while keeping tank {prot} continuously supplied by {src}" if prot else ""
        )
        return (
            f"What is the minimum set of currently OPEN (hollow white) valves you must close to completely cut off all flow from {src} to tank {tgt}{prot_clause}? "
            "Remember intersecting pipes connect ONLY at solid circular junction dots, and check valves (CK) permit one-way flow only. "
            "List the exact valve IDs comma-separated in alphabetical order (e.g. FINAL ANSWER: V-88, V-89)."
            + fmt_tail
        )
    if skill == "fault_impact_flow":
        fv = ", ".join(params["fault_valves"])
        tgt = params["target_id"]
        return (
            "Each active feed header supplies its labeled LPM flow split equally among all downstream tanks it currently reaches "
            "(zero LPM if a header reaches no tanks; flows from multiple feed headers into the same tank add together). "
            f"If valve(s) {fv} fail CLOSED (while all other shown valves, check valves, and dot-junction rules stay unchanged), "
            f"what total flow in LPM reaches tank {tgt}? Give only an integer (e.g. FINAL ANSWER: 999)."
            + fmt_tail
        )
    if skill == "single_point_bottleneck":
        src = params["source_id"]
        tgt = params["target_id"]
        cands = ", ".join(params["candidate_valves"])
        return (
            f"Consider flow from feed header {src} to tank {tgt}. "
            f"Closing which SINGLE currently OPEN valve among [{cands}] would completely block all flow from {src} to {tgt}? "
            "Check bypass loops and remember lines crossing without a junction dot do not connect. "
            "Give the single valve ID (e.g. FINAL ANSWER: V-84), or NONE if no single valve in that list isolates the tank."
            + fmt_tail
        )
    raise ValueError(f"Unknown skill: {skill}")


def _iter_skill_candidates(
    scene: SceneSpec, skill: str, rng: random.Random
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield candidate (params, solve_primary_result) pairs for a scene so twins never waste valid scenes."""
    sources = sorted(u.node_id for u in scene.units if u.kind == "source")
    sinks = sorted(u.node_id for u in scene.units if u.kind == "sink")
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []

    if skill == "reachable_sinks":
        srcs = list(sources)
        rng.shuffle(srcs)
        for src in srcs:
            params = {"source_id": src}
            candidates.append((params, solve_primary(scene, skill, params)))
        return candidates

    if skill == "cross_contamination":
        pairs = [(s, t) for s in sources for t in sinks]
        rng.shuffle(pairs)
        for s, t in pairs[:4]:
            params = {"source_id": s, "target_id": t}
            candidates.append((params, solve_primary(scene, skill, params)))
        return candidates

    if skill == "valve_isolation_min":
        pairs = [(s, t) for s in sources for t in sinks]
        rng.shuffle(pairs)
        for s, t in pairs:
            other_sinks = [os for os in sinks if os != t]
            rng.shuffle(other_sinks)
            for prot in [None] + other_sinks:
                params = {"source_id": s, "target_id": t, "protect_id": prot}
                try:
                    res = solve_primary(scene, skill, params)
                except ValueError:
                    continue
                if res["answer"] != "ALREADY_ISOLATED":
                    candidates.append((params, res))
                    if len(candidates) >= 6:
                        return candidates
        return candidates

    if skill == "fault_impact_flow":
        open_vs = [v.valve_id for v in scene.valves if v.is_open]
        if not open_vs:
            return []
        rng.shuffle(open_vs)
        sinks_shuf = list(sinks)
        rng.shuffle(sinks_shuf)
        for tgt in sinks_shuf:
            for vid in open_vs:
                params = {"fault_valves": [vid], "target_id": tgt}
                try:
                    res = solve_primary(scene, skill, params)
                except ValueError:
                    continue
                if res["decoy_answers"] or int(res["answer"]) > 0:
                    candidates.append((params, res))
                    if len(candidates) >= 6:
                        return candidates
        return candidates

    if skill == "single_point_bottleneck":
        pairs = [(s, t) for s in sources for t in sinks]
        rng.shuffle(pairs)
        open_vs = sorted(v.valve_id for v in scene.valves if v.is_open)
        if len(open_vs) < 4:
            return []
        for s, t in pairs:
            for _ in range(8):
                cands = sorted(rng.sample(open_vs, 4))
                params = {"source_id": s, "target_id": t, "candidate_valves": cands}
                try:
                    res = solve_primary(scene, skill, params)
                except ValueError:
                    continue
                candidates.append((params, res))
                if len(candidates) >= 6:
                    return candidates
        return candidates

    raise ValueError(f"Unknown skill: {skill}")


def _build_counterfactual_twin(
    base_scene: SceneSpec,
    skill: str,
    params: dict[str, Any],
    base_answer: str,
    rng: random.Random,
) -> tuple[SceneSpec, dict[str, Any]] | None:
    """Create minimal-edit twin (flip 1 valve OR 1 check-valve) keeping identical question text, flipped answer."""
    opp = {"E": "W", "W": "E", "N": "S", "S": "N"}

    # Try flipping 1 valve open<->closed
    valve_indices = list(range(len(base_scene.valves)))
    rng.shuffle(valve_indices)
    for idx in valve_indices:
        # Never flip a valve that is literally named in fault_valves or candidate_valves if trivial
        v = base_scene.valves[idx]
        if skill == "fault_impact_flow" and v.valve_id in params.get("fault_valves", []):
            continue
        twin = SceneSpec.from_dict(copy.deepcopy(base_scene.to_dict()))
        twin.scene_id = base_scene.scene_id + "_twin"
        twin.valves[idx].is_open = not twin.valves[idx].is_open
        try:
            res = solve_primary(twin, skill, params)
            ind = solve_independent(twin.to_dict(), skill, params)
        except ValueError:
            continue
        if res["answer"] != base_answer and res["answer"] == ind:
            if skill == "valve_isolation_min" and res["answer"] == "ALREADY_ISOLATED":
                continue
            return twin, res

    # Fallback: try flipping 1 check valve direction
    check_indices = list(range(len(base_scene.checks)))
    rng.shuffle(check_indices)
    for idx in check_indices:
        twin = SceneSpec.from_dict(copy.deepcopy(base_scene.to_dict()))
        twin.scene_id = base_scene.scene_id + "_twin"
        twin.checks[idx].direction = opp[twin.checks[idx].direction]
        try:
            res = solve_primary(twin, skill, params)
            ind = solve_independent(twin.to_dict(), skill, params)
        except ValueError:
            continue
        if res["answer"] != base_answer and res["answer"] == ind:
            if skill == "valve_isolation_min" and res["answer"] == "ALREADY_ISOLATED":
                continue
            return twin, res

    return None


def generate_task_family_bundle(
    seed: int,
    tier: int,
    skill: str,
    include_twin: bool = True,
    nuisance_kind: str | None = None,
) -> list[TaskBundle]:
    """Generate a base task plus optional counterfactual twin and nuisance variant."""
    for offset in range(60):
        cur_seed = seed + offset * 97
        rng = random.Random(cur_seed)
        try:
            scene = sample_base_scene(cur_seed, tier, skill)
            cand_list = _iter_skill_candidates(scene, skill, rng)
        except Exception:
            continue
        if not cand_list:
            continue

        chosen_bundle: tuple[dict[str, Any], dict[str, Any], tuple[SceneSpec, dict[str, Any]] | None] | None = None
        for params, res in cand_list:
            try:
                ind_ans = solve_independent(scene.to_dict(), skill, params)
            except Exception:
                continue
            if ind_ans != res["answer"]:
                continue

            twin_pair: tuple[SceneSpec, dict[str, Any]] | None = None
            if include_twin:
                twin_pair = _build_counterfactual_twin(scene, skill, params, res["answer"], rng)
                if twin_pair is None:
                    continue
            chosen_bundle = (params, res, twin_pair)
            break

        if chosen_bundle is None:
            continue
        params, res, twin_pair = chosen_bundle

        question = build_question_text(skill, params)
        twin_group = f"tg_{cur_seed}_{skill}_t{tier}"
        base_id = f"{twin_group}_A"

        bundles = [
            TaskBundle(
                task_id=base_id,
                seed=cur_seed,
                tier=tier,
                skill=skill,
                question=question,
                answer_type=ANSWER_TYPES[skill],
                ref_answer=res["answer"],
                params=params,
                steps=res["steps"],
                decoy_answers=res["decoy_answers"],
                scene=scene,
                variant="base",
                twin_group=twin_group,
                nuisance_kind=None,
            )
        ]

        if twin_pair is not None:
            t_scene, t_res = twin_pair
            bundles.append(
                TaskBundle(
                    task_id=f"{twin_group}_B",
                    seed=cur_seed,
                    tier=tier,
                    skill=skill,
                    question=question,
                    answer_type=ANSWER_TYPES[skill],
                    ref_answer=t_res["answer"],
                    params=params,
                    steps=t_res["steps"],
                    decoy_answers=t_res["decoy_answers"],
                    scene=t_scene,
                    variant="twin",
                    twin_group=twin_group,
                    nuisance_kind=None,
                )
            )

        if nuisance_kind is not None:
            n_scene = SceneSpec.from_dict(copy.deepcopy(scene.to_dict()))
            n_scene.scene_id = scene.scene_id + f"_{nuisance_kind}"
            if nuisance_kind == "nuisance_theme":
                n_scene.theme = "blueprint_cad"
            bundles.append(
                TaskBundle(
                    task_id=f"{twin_group}_N_{nuisance_kind}",
                    seed=cur_seed,
                    tier=tier,
                    skill=skill,
                    question=question,
                    answer_type=ANSWER_TYPES[skill],
                    ref_answer=res["answer"],
                    params=params,
                    steps=res["steps"],
                    decoy_answers=res["decoy_answers"],
                    scene=n_scene,
                    variant=nuisance_kind,
                    twin_group=twin_group,
                    nuisance_kind=nuisance_kind,
                )
            )
        return bundles

    raise RuntimeError(f"Could not generate valid task bundle for seed={seed}, tier={tier}, skill={skill}")
