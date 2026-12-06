"""Canonical data-first schemas and deterministic serialization for PipingFlow."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


CANVAS_W = 1600
CANVAS_H = 1200
VIEWPORT_X0 = 60
VIEWPORT_Y0 = 120
VIEWPORT_X1 = 1540
VIEWPORT_Y1 = 1045

DIFFICULTY_PROFILES: dict[int, dict[str, Any]] = {
    1: {
        "name": "tier1_standard",
        "num_sources": 2,
        "num_sinks": 3,
        "num_mid": 2,
        "min_crossings": 2,
        "max_crossings": 4,
        "crossing_style": "jump_arc",
        "pipe_palette": "color_coded",
        "min_valves": 5,
        "max_valves": 8,
        "min_checks": 1,
        "max_checks": 2,
    },
    2: {
        "name": "tier2_dense",
        "num_sources": 2,
        "num_sinks": 4,
        "num_mid": 3,
        "min_crossings": 4,
        "max_crossings": 8,
        "crossing_style": "plain_no_dot",
        "pipe_palette": "color_coded",
        "min_valves": 7,
        "max_valves": 12,
        "min_checks": 2,
        "max_checks": 4,
    },
    3: {
        "name": "tier3_industrial_monochrome",
        "num_sources": 3,
        "num_sinks": 4,
        "num_mid": 4,
        "min_crossings": 6,
        "max_crossings": 14,
        "crossing_style": "plain_no_dot",
        "pipe_palette": "monochrome",
        "min_valves": 10,
        "max_valves": 16,
        "min_checks": 3,
        "max_checks": 5,
    },
}

SKILLS = (
    "reachable_sinks",
    "cross_contamination",
    "valve_isolation_min",
    "fault_impact_flow",
    "single_point_bottleneck",
)

ANSWER_TYPES = {
    "reachable_sinks": "set",
    "cross_contamination": "yes_no",
    "valve_isolation_min": "set",
    "fault_impact_flow": "integer",
    "single_point_bottleneck": "mcq",
}

REFERENCES = [
    "ISA-5.1-2024 Instrumentation Symbols and Identification (valve bowtie, check valve, and crossing conventions)",
    "ISO 10628-2:2012 Diagrams for the chemical and petrochemical industry — Graphical symbols",
    "CCPS Guidelines for Safe Process Operations and Maintenance (positive isolation and bypass hazard analysis)",
]


@dataclass
class UnitNode:
    node_id: str
    kind: str  # "source" | "sink"
    gx: int
    gy: int
    px: int
    py: int
    width: int
    height: int
    flow_lpm: int = 0
    stream_color_idx: int = 0


@dataclass
class JunctionNode:
    node_id: str
    gx: int
    gy: int
    px: int
    py: int
    degree: int = 3


@dataclass
class ValveSymbol:
    valve_id: str
    edge_id: str
    is_open: bool
    px: int
    py: int
    orientation: str  # "H" | "V"
    tag_px: int
    tag_py: int


@dataclass
class CheckValveSymbol:
    check_id: str
    edge_id: str
    direction: str  # "E" | "W" | "N" | "S"
    px: int
    py: int
    tag_px: int
    tag_py: int


@dataclass
class PipeEdge:
    edge_id: str
    u: str
    v: str
    points_grid: list[list[int]]
    points_px: list[list[int]]
    stream_idx: int = 0
    directed_hint: str | None = None  # "u_to_v" | "v_to_u" | None (bidirectional unless check valve)
    valves: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)


@dataclass
class CrossingSpec:
    gx: int
    gy: int
    px: int
    py: int
    horiz_edge_id: str
    vert_edge_id: str
    style: str  # "jump_arc" | "plain_no_dot"


@dataclass
class SceneSpec:
    scene_id: str
    seed: int
    tier: int
    sheet_code: str
    crossing_style: str
    pipe_palette: str
    theme: str
    units: list[UnitNode]
    junctions: list[JunctionNode]
    edges: list[PipeEdge]
    valves: list[ValveSymbol]
    checks: list[CheckValveSymbol]
    crossings: list[CrossingSpec]
    grid_origin_px: list[int]
    cell_w: int
    cell_h: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneSpec":
        return cls(
            scene_id=data["scene_id"],
            seed=data["seed"],
            tier=data["tier"],
            sheet_code=data["sheet_code"],
            crossing_style=data["crossing_style"],
            pipe_palette=data["pipe_palette"],
            theme=data["theme"],
            units=[UnitNode(**u) for u in data["units"]],
            junctions=[JunctionNode(**j) for j in data["junctions"]],
            edges=[PipeEdge(**e) for e in data["edges"]],
            valves=[ValveSymbol(**v) for v in data["valves"]],
            checks=[CheckValveSymbol(**c) for c in data["checks"]],
            crossings=[CrossingSpec(**cr) for cr in data["crossings"]],
            grid_origin_px=list(data["grid_origin_px"]),
            cell_w=int(data["cell_w"]),
            cell_h=int(data["cell_h"]),
        )


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
