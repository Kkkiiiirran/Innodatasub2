"""Zero-JSON pixel-only P&ID reconstruction witness for PipingFlow.

Reads ONLY the rendered PNG image pixels (plus public task parameters such as target/source IDs
from the question) and independently reconstructs:
  - Unit boxes (S-*, T-*) and feed flow rates (LPM) via deterministic monospace glyph matching
  - Valve tag pills (V-*) and OPEN vs CLOSED bowtie states from interior grayscale luminance
  - Check-valve tag pills (CK-*) and flow directions (E/W/N/S) from asymmetric triangle taper
  - Orthogonal pipe network, T-junction solder dots vs non-connecting cross-overs (plain / jump-arc)
Then solves the requested task directly on the pixel-reconstructed NetworkX DiGraph.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image
from scipy import ndimage


ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
CANONICAL_W = 1600
CANONICAL_H = 1200


@dataclass
class PixelUnit:
    node_id: str
    kind: str  # "source" | "sink"
    flow_lpm: int
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    cx: int
    cy: int


@dataclass
class PixelValve:
    valve_id: str
    is_open: bool
    cx: int
    cy: int
    orientation: str
    tag_bbox: tuple[int, int, int, int]


@dataclass
class PixelCheck:
    check_id: str
    direction: str  # "E" | "W" | "N" | "S"
    cx: int
    cy: int
    tag_bbox: tuple[int, int, int, int]


@dataclass
class PixelGraph:
    units: dict[str, PixelUnit]
    valves: dict[str, PixelValve]
    checks: dict[str, PixelCheck]
    junctions: list[tuple[int, int]]
    crossings: list[tuple[int, int]]
    graph: nx.DiGraph
    all_edges_meta: list[dict[str, Any]] = field(default_factory=list)


@lru_cache(maxsize=1)
def _glyph_templates() -> dict[str, np.ndarray]:
    """Render reference DejaVu Sans Mono bold glyphs on tiny white canvas (zero scene access)."""
    templates: dict[str, np.ndarray] = {}
    fig = plt.figure(figsize=(1.0, 1.0), dpi=100, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(100, 0)
    ax.set_axis_off()

    for ch in ALPHABET:
        ax.clear()
        ax.set_xlim(0, 100)
        ax.set_ylim(100, 0)
        ax.set_axis_off()
        ax.text(
            50,
            50,
            ch,
            fontsize=24,
            fontweight="bold",
            fontfamily="DejaVu Sans Mono",
            color="#000000",
            va="center",
            ha="center",
        )
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        gray = (0.299 * buf[..., 0] + 0.587 * buf[..., 1] + 0.114 * buf[..., 2])
        mask = gray < 180
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        crop = 255.0 - gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        pil = Image.fromarray(crop.astype(np.uint8)).resize((14, 18), Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        templates[ch] = arr
    plt.close(fig)
    return templates


def _decode_line_crop(gray_patch: np.ndarray, allowed_chars: str | None = None) -> str:
    """Decode one horizontal line of DejaVu Sans Mono text from a grayscale crop."""
    templates = _glyph_templates()
    cand_chars = allowed_chars if allowed_chars is not None else ALPHABET
    inv = 255.0 - gray_patch.astype(np.float32)
    # Use crisp core-stroke threshold so JPEG/AA halos don't fuse neighboring characters
    ink = gray_patch < 130
    if not np.any(ink):
        ink = gray_patch < 155
    if not np.any(ink):
        return ""

    # Trim top/bottom blank margin
    ys, xs = np.where(ink)
    ink_trim = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    inv_trim = inv[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    line_h = ink_trim.shape[0]

    # Segment character columns using vertical ink projection
    col_has = np.any(ink_trim, axis=0)
    raw_spans: list[tuple[int, int]] = []
    in_span = False
    start = 0
    for idx, flag in enumerate(col_has):
        if flag and not in_span:
            start = idx
            in_span = True
        elif not flag and in_span:
            raw_spans.append((start, idx))
            in_span = False
    if in_span:
        raw_spans.append((start, len(col_has)))

    # Split any fused multi-character span (width > ~0.95 * line_h) at minimum ink column
    max_single_w = max(9, int(round(line_h * 0.95)))
    spans: list[tuple[int, int]] = []
    queue = list(raw_spans)
    while queue:
        a, b = queue.pop(0)
        w = b - a
        if w > max_single_w and w >= 10:
            col_counts = np.sum(ink_trim[:, a:b], axis=0)
            lo = max(2, int(w * 0.30))
            hi = min(w - 2, int(w * 0.72))
            if hi > lo:
                split_rel = lo + int(np.argmin(col_counts[lo:hi]))
                queue.insert(0, (a + split_rel, b))
                queue.insert(0, (a, a + split_rel))
                continue
        spans.append((a, b))

    if not spans:
        return ""

    widths = [b - a for a, b in spans]
    est_pitch = max(6.0, float(np.median(widths)) * 1.1)

    chars: list[str] = []
    prev_end: int | None = None
    for a, b in spans:
        if prev_end is not None and (a - prev_end) > max(4.0, est_pitch * 0.58):
            chars.append(" ")
        sub_ink = ink_trim[:, a:b]
        ry, _ = np.where(sub_ink)
        if len(ry) == 0:
            continue
        ch_crop = inv_trim[ry.min() : ry.max() + 1, a:b]
        ch_h, ch_w = ch_crop.shape
        if ch_h <= max(3, int(line_h * 0.35)) and ch_w >= 3:
            chars.append("-")
            prev_end = b
            continue

        pil = Image.fromarray(np.clip(ch_crop, 0, 255).astype(np.uint8)).resize(
            (14, 18), Image.Resampling.BILINEAR
        )
        vec = np.asarray(pil, dtype=np.float32)
        nrm = float(np.linalg.norm(vec))
        if nrm <= 1e-6:
            continue
        vec = vec / nrm

        best_ch = "?"
        best_sim = -1.0
        for t_ch in cand_chars:
            t_arr = templates.get(t_ch)
            if t_arr is None:
                continue
            if t_ch == "-" and ch_h > ch_w * 0.85:
                continue
            if t_ch != "-" and ch_h < 5 and ch_w >= 4:
                continue
            sim = float(np.sum(vec * t_arr))
            if sim > best_sim:
                best_sim = sim
                best_ch = t_ch
        chars.append(best_ch)
        prev_end = b

    return "".join(chars).strip()


def _decode_bbox_text(gray: np.ndarray, bbox: tuple[int, int, int, int]) -> list[str]:
    """Extract 1 or 2 text lines strictly inside a box interior (shrunk 4 px past border)."""
    x0, y0, x1, y1 = bbox
    ix0, iy0 = x0 + 4, y0 + 4
    ix1, iy1 = x1 - 4, y1 - 4
    if ix1 <= ix0 or iy1 <= iy0:
        return []
    patch = gray[iy0:iy1, ix0:ix1]
    ink = patch < 155
    row_has = np.any(ink, axis=1)
    lines: list[str] = []
    in_row = False
    rstart = 0
    for r, flag in enumerate(row_has):
        if flag and not in_row:
            rstart = r
            in_row = True
        elif not flag and in_row:
            if r - rstart >= 4:
                txt = _decode_line_crop(patch[rstart:r, :])
                if txt:
                    lines.append(txt)
            in_row = False
    if in_row and (len(row_has) - rstart) >= 4:
        txt = _decode_line_crop(patch[rstart:, :])
        if txt:
            lines.append(txt)
    return lines


def _normalize_canvas(img_rgb: np.ndarray) -> np.ndarray:
    """Detect outer engineering border and crop/normalize to canonical 1600x1200 RGB."""
    h, w, _ = img_rgb.shape
    if h == CANONICAL_H and w == CANONICAL_W:
        return img_rgb

    gray = 0.299 * img_rgb[..., 0] + 0.587 * img_rgb[..., 1] + 0.114 * img_rgb[..., 2]
    dark = gray < 120
    # Find outermost row and col lines covering > 70% of span
    row_cov = np.mean(dark, axis=1)
    col_cov = np.mean(dark, axis=0)
    cand_rows = np.where(row_cov > 0.65)[0]
    cand_cols = np.where(col_cov > 0.65)[0]
    if len(cand_rows) >= 2 and len(cand_cols) >= 2:
        fy0 = int(cand_rows[0])
        fy1 = int(cand_rows[-1])
        fx0 = int(cand_cols[0])
        fx1 = int(cand_cols[-1])
        # Frame was drawn from 24..1576 (span 1552) and 24..1176 (span 1152)
        if abs((fx1 - fx0) - (CANONICAL_W - 48)) <= 20 and abs((fy1 - fy0) - (CANONICAL_H - 48)) <= 20:
            cx0 = max(0, fx0 - 24)
            cy0 = max(0, fy0 - 24)
            cx1 = min(w, cx0 + CANONICAL_W)
            cy1 = min(h, cy0 + CANONICAL_H)
            crop = img_rgb[cy0:cy1, cx0:cx1]
            if crop.shape[0] == CANONICAL_H and crop.shape[1] == CANONICAL_W:
                return crop

    pil = Image.fromarray(img_rgb).resize((CANONICAL_W, CANONICAL_H), Image.Resampling.BILINEAR)
    return np.asarray(pil)


def _find_enclosed_boxes(gray: np.ndarray) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Find Unit Boxes and Tag Pills from light connected interiors inside the schematic viewport."""
    vp_y0, vp_y1 = 112, 1054
    vp_x0, vp_x1 = 35, 1565
    sub = gray[vp_y0:vp_y1, vp_x0:vp_x1]

    # Slightly dilate/close border pixels so subtle 1.3px borders (even JPEG-compressed) never leak
    border_ink = sub < 175
    border_closed = ndimage.binary_closing(border_ink, structure=np.ones((3, 3), dtype=bool))
    light = ~border_closed

    labeled, num = ndimage.label(light)
    slices = ndimage.find_objects(labeled)

    unit_boxes: list[tuple[int, int, int, int]] = []
    tag_pills: list[tuple[int, int, int, int]] = []

    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ry0, ry1 = sl[0].start, sl[0].stop
        rx0, rx1 = sl[1].start, sl[1].stop
        bw = rx1 - rx0
        bh = ry1 - ry0
        # Skip exterior background component
        if bw > 400 or bh > 300:
            continue
        area = int(np.sum(labeled[sl] == idx))
        fill_ratio = area / max(1, bw * bh)

        gx0 = vp_x0 + rx0 - 2
        gy0 = vp_y0 + ry0 - 2
        gx1 = vp_x0 + rx1 + 2
        gy1 = vp_y0 + ry1 + 2

        if 82 <= bw <= 125 and 42 <= bh <= 72 and fill_ratio > 0.72:
            unit_boxes.append((gx0, gy0, gx1, gy1))
        elif 40 <= bw <= 66 and 14 <= bh <= 30 and fill_ratio > 0.72:
            tag_pills.append((gx0, gy0, gx1, gy1))

    return unit_boxes, tag_pills


def _locate_symbol_for_tag(
    gray: np.ndarray,
    tag_bbox: tuple[int, int, int, int],
    masked_pipes: np.ndarray,
) -> tuple[int, int, str]:
    """Given a tag pill bbox (V-* or CK-*), locate its nearest pipe segment and symbol center."""
    x0, y0, x1, y1 = tag_bbox
    tx = (x0 + x1) // 2
    ty = (y0 + y1) // 2

    # Tag pills sit at (sym_x, sym_y ± 30/40) for horizontal pipes, or (sym_x ± 42/48, sym_y) for vertical pipes
    best_score = -1.0
    best_cx, best_cy, best_ori = tx, ty, "H"

    # Search candidate offsets on horizontal pipes directly above/below tag
    for dy in range(-45, 46):
        if abs(dy) < 20:
            continue
        cy = ty + dy
        if not (120 <= cy <= 1045) or tx - 26 < 40 or tx + 26 > 1560:
            continue
        left_ink = float(np.mean(masked_pipes[cy - 2 : cy + 3, tx - 26 : tx - 17]))
        right_ink = float(np.mean(masked_pipes[cy - 2 : cy + 3, tx + 18 : tx + 27]))
        # Check symbol silhouette strictly OUTSIDE the central 5px pipe track (|d_perp| in [4..10])
        top_wing = float(np.mean(masked_pipes[cy - 11 : cy - 3, tx - 15 : tx + 16]))
        bot_wing = float(np.mean(masked_pipes[cy + 4 : cy + 12, tx - 15 : tx + 16]))
        wing_ink = 0.5 * (top_wing + bot_wing)
        if left_ink > 0.35 and right_ink > 0.35 and wing_ink > 0.08:
            score = (left_ink + right_ink) + wing_ink * 3.0 - abs(dy) * 0.02
            if score > best_score:
                best_score = score
                best_cx, best_cy, best_ori = tx, cy, "H"

    # Search candidate offsets on vertical pipes directly left/right of tag
    for dx in range(-52, 53):
        if abs(dx) < 28:
            continue
        cx = tx + dx
        if not (40 <= cx <= 1560) or ty - 26 < 120 or ty + 26 > 1045:
            continue
        top_ink = float(np.mean(masked_pipes[ty - 26 : ty - 17, cx - 2 : cx + 3]))
        bot_ink = float(np.mean(masked_pipes[ty + 18 : ty + 27, cx - 2 : cx + 3]))
        left_wing = float(np.mean(masked_pipes[ty - 15 : ty + 16, cx - 11 : cx - 3]))
        right_wing = float(np.mean(masked_pipes[ty - 15 : ty + 16, cx + 4 : cx + 12]))
        wing_ink = 0.5 * (left_wing + right_wing)
        if top_ink > 0.35 and bot_ink > 0.35 and wing_ink > 0.08:
            score = (top_ink + bot_ink) + wing_ink * 3.0 - abs(dx) * 0.02
            if score > best_score:
                best_score = score
                best_cx, best_cy, best_ori = cx, ty, "V"

    if best_score < 0:
        raise ValueError(f"Could not locate pipe symbol near tag bbox {tag_bbox}")
    return best_cx, best_cy, best_ori


def _classify_valve_open_from_pixels(
    gray: np.ndarray, cx: int, cy: int, orientation: str
) -> bool:
    """Inspect bowtie interior pixels strictly from PNG to decide OPEN (white) vs CLOSED (filled)."""
    if orientation == "H":
        # Two triangle wing interiors centered near (cx-8, cy) and (cx+8, cy)
        left_wing = gray[cy - 4 : cy + 5, cx - 12 : cx - 5]
        right_wing = gray[cy - 4 : cy + 5, cx + 6 : cx + 13]
    else:
        left_wing = gray[cy - 12 : cy - 5, cx - 4 : cx + 5]
        right_wing = gray[cy + 6 : cy + 13, cx - 4 : cx + 5]

    wing_mean = float(0.5 * (np.mean(left_wing) + np.mean(right_wing)))
    # OPEN is ~245-255, CLOSED (ink or dark red) is ~20-90
    if wing_mean > 175.0:
        return True
    if wing_mean < 135.0:
        return False
    raise ValueError(f"Ambiguous valve bowtie interior luminance {wing_mean:.1f} at ({cx},{cy})")


def _classify_check_direction_from_pixels(
    gray: np.ndarray, cx: int, cy: int, orientation: str
) -> str:
    """Determine check valve pointing direction E/W/N/S by comparing wing ink thickness along axis."""
    ink = gray < 145
    if orientation == "H":
        # Measure perpendicular ink thickness excluding the central 3px pipe (|dy| in [4..10])
        wing_ink = np.concatenate([ink[cy - 10 : cy - 3, cx - 14 : cx + 15], ink[cy + 4 : cy + 11, cx - 14 : cx + 15]], axis=0)
        # Base is wider at one side; near base end (-8..-3) vs tip end (+3..+8) excluding stop bar at ±12
        left_mass = int(np.sum(wing_ink[:, 5:11]))   # x = cx - 9 .. cx - 4
        right_mass = int(np.sum(wing_ink[:, 18:24])) # x = cx + 4 .. cx + 9
        if left_mass > right_mass:
            return "E"
        if right_mass > left_mass:
            return "W"
        raise ValueError(f"Symmetric horizontal check valve ink at ({cx},{cy}): L={left_mass}, R={right_mass}")
    else:
        wing_ink = np.concatenate([ink[cy - 14 : cy + 15, cx - 10 : cx - 3], ink[cy - 14 : cy + 15, cx + 4 : cx + 11]], axis=1)
        top_mass = int(np.sum(wing_ink[5:11, :]))    # y = cy - 9 .. cy - 4
        bot_mass = int(np.sum(wing_ink[18:24, :]))   # y = cy + 4 .. cy + 9
        if top_mass > bot_mass:
            return "S"
        if bot_mass > top_mass:
            return "N"
        raise ValueError(f"Symmetric vertical check valve ink at ({cx},{cy}): T={top_mass}, B={bot_mass}")


def _cluster_1d(vals: list[int], tol: int = 5) -> list[int]:
    if not vals:
        return []
    vals = sorted(vals)
    groups: list[list[int]] = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [int(round(sum(g) / len(g))) for g in groups]


def extract_graph_from_pixels(png_path: str | Path) -> PixelGraph:
    """Reconstruct complete P&ID graph purely from PNG pixels with zero access to data JSON."""
    raw = np.asarray(Image.open(png_path).convert("RGB"))
    rgb = _normalize_canvas(raw)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    unit_boxes, tag_pills = _find_enclosed_boxes(gray)

    # 1. Decode all Unit Boxes (Sources + Sinks)
    units: dict[str, PixelUnit] = {}
    for bbox in unit_boxes:
        lines = _decode_bbox_text(gray, bbox)
        if not lines:
            continue
        uid = lines[0].replace(" ", "").upper()
        # Clean common '-' confusion if needed
        if uid.startswith("S") and "-" not in uid and len(uid) >= 2:
            uid = "S-" + uid[1:]
        if uid.startswith("T") and "-" not in uid and len(uid) >= 2:
            uid = "T-" + uid[1:]

        flow_lpm = 0
        kind = "source" if uid.startswith("S-") else "sink"
        if len(lines) >= 2:
            # Re-decode numeric flow prefix strictly against digits "0123456789" to avoid 8/B or 0/O confusion
            x0, y0, x1, y1 = bbox
            patch_lpm = gray[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4]
            row_has = np.any(patch_lpm < 130, axis=1)
            row_bands: list[tuple[int, int]] = []
            in_r, r0 = False, 0
            for r, fl in enumerate(row_has):
                if fl and not in_r:
                    r0, in_r = r, True
                elif not fl and in_r:
                    if r - r0 >= 4:
                        row_bands.append((r0, r))
                    in_r = False
            if in_r and len(row_has) - r0 >= 4:
                row_bands.append((r0, len(row_has)))
            if len(row_bands) >= 2:
                r_a, r_b = row_bands[1]
                # Flow number sits on the left half before "LPM"
                num_str = _decode_line_crop(patch_lpm[r_a:r_b, : (patch_lpm.shape[1] // 2) + 4], allowed_chars="0123456789")
                digits = "".join(ch for ch in num_str if ch.isdigit())
            else:
                digits = "".join(ch for ch in lines[1] if ch.isdigit())
            if digits:
                flow_lpm = int(digits)
        x0, y0, x1, y1 = bbox
        units[uid] = PixelUnit(
            node_id=uid,
            kind=kind,
            flow_lpm=flow_lpm,
            bbox=bbox,
            cx=(x0 + x1) // 2,
            cy=(y0 + y1) // 2,
        )

    # 2. Build clean pipe-only mask (erase unit boxes & tag pills & legend/header)
    pipe_ink = (gray < 145).copy()
    pipe_ink[:112, :] = False
    pipe_ink[1055:, :] = False
    pipe_ink[:, :35] = False
    pipe_ink[:, 1565:] = False

    for bbox in unit_boxes:
        x0, y0, x1, y1 = bbox
        pipe_ink[max(0, y0 - 2) : y1 + 3, max(0, x0 - 2) : x1 + 3] = False
    for bbox in tag_pills:
        x0, y0, x1, y1 = bbox
        pipe_ink[max(0, y0 - 2) : y1 + 3, max(0, x0 - 2) : x1 + 3] = False

    # 3. Decode all Tag Pills (V-*, CK-*) and bind them to pipe symbols
    valves: dict[str, PixelValve] = {}
    checks: dict[str, PixelCheck] = {}

    for bbox in tag_pills:
        lines = _decode_bbox_text(gray, bbox)
        if not lines:
            continue
        tid = lines[0].replace(" ", "").upper()
        if tid.startswith("V") and "-" not in tid and len(tid) >= 2:
            tid = "V-" + tid[1:]
        elif tid.startswith("CK") and "-" not in tid and len(tid) >= 3:
            tid = "CK-" + tid[2:]

        cx, cy, ori = _locate_symbol_for_tag(gray, bbox, pipe_ink)
        if tid.startswith("V-"):
            is_open = _classify_valve_open_from_pixels(gray, cx, cy, ori)
            valves[tid] = PixelValve(
                valve_id=tid,
                is_open=is_open,
                cx=cx,
                cy=cy,
                orientation=ori,
                tag_bbox=bbox,
            )
        elif tid.startswith("CK-"):
            cdir = _classify_check_direction_from_pixels(gray, cx, cy, ori)
            checks[tid] = PixelCheck(
                check_id=tid,
                direction=cdir,
                cx=cx,
                cy=cy,
                tag_bbox=bbox,
            )

    # 4. Bridge symbol footprints on pipe_ink so pipes trace straight through valves/checks/pumps
    trace_mask = pipe_ink.copy()
    for v in valves.values():
        if v.orientation == "H":
            trace_mask[v.cy - 14 : v.cy + 15, v.cx - 18 : v.cx + 19] = False
            trace_mask[v.cy - 1 : v.cy + 2, v.cx - 18 : v.cx + 19] = True
        else:
            trace_mask[v.cy - 18 : v.cy + 19, v.cx - 14 : v.cx + 15] = False
            trace_mask[v.cy - 18 : v.cy + 19, v.cx - 1 : v.cx + 2] = True

    for c in checks.values():
        if c.direction in ("E", "W"):
            trace_mask[c.cy - 14 : c.cy + 15, c.cx - 16 : c.cx + 17] = False
            trace_mask[c.cy - 1 : c.cy + 2, c.cx - 16 : c.cx + 17] = True
        else:
            trace_mask[c.cy - 16 : c.cy + 17, c.cx - 14 : c.cx + 15] = False
            trace_mask[c.cy - 16 : c.cy + 17, c.cx - 1 : c.cx + 2] = True

    # Bridge source pumps cleanly and extend unit inlets/outlets right up to unit box edges
    for u in units.values():
        if u.kind == "source":
            px_p, py_p = u.bbox[2] + 26, u.cy
            trace_mask[py_p - 15 : py_p + 16, px_p - 15 : px_p + 16] = False
            trace_mask[py_p - 1 : py_p + 2, max(0, u.bbox[2] - 2) : px_p + 22] = True
        else:
            # Extend sink inlet to overlap sink bbox edge cleanly
            trace_mask[u.cy - 1 : u.cy + 2, max(0, u.bbox[0] - 8) : u.bbox[0] + 4] = True

    # Extract ONLY genuine horizontal & vertical pipe strokes (>= 24px contiguous straight runs)
    # This completely ignores solder dots, jump arcs, valve diagonals, and triangle edges!
    h_pipes_only = ndimage.binary_opening(trace_mask, structure=np.ones((1, 24), dtype=bool))
    v_pipes_only = ndimage.binary_opening(trace_mask, structure=np.ones((24, 1), dtype=bool))

    cand_y = _cluster_1d([int(y) for y in np.where(np.sum(h_pipes_only, axis=1) >= 24)[0]], tol=4)
    cand_x = _cluster_1d([int(x) for x in np.where(np.sum(v_pipes_only, axis=0) >= 24)[0]], tol=4)

    # Bridge jump_arc gaps along each horizontal lane y in cand_y
    for y in cand_y:
        band = np.any(h_pipes_only[y - 2 : y + 3, :], axis=0)
        xs = np.where(band)[0]
        if len(xs) < 2:
            continue
        for a, b in zip(xs[:-1], xs[1:]):
            gap = b - a
            if 10 <= gap <= 30:
                mid = (a + b) // 2
                if np.any(trace_mask[max(0, y - 14) : max(0, y - 5), mid - 5 : mid + 6]):
                    h_pipes_only[y - 1 : y + 2, a : b + 1] = True

    # 5. Extract maximal contiguous horizontal & vertical intervals along cand_y and cand_x
    h_intervals: list[tuple[int, int, int]] = []  # (y, x0, x1)
    for y in cand_y:
        band = np.any(h_pipes_only[y - 2 : y + 3, :], axis=0)
        band = ndimage.binary_closing(band, structure=np.ones(7, dtype=bool))
        xs = np.where(band)[0]
        if len(xs) == 0:
            continue
        start = int(xs[0])
        prev = int(xs[0])
        for cur in xs[1:]:
            cur_i = int(cur)
            if cur_i - prev > 4:
                if prev - start >= 20:
                    h_intervals.append((y, start, prev))
                start = cur_i
            prev = cur_i
        if prev - start >= 20:
            h_intervals.append((y, start, prev))

    v_intervals: list[tuple[int, int, int]] = []  # (x, y0, y1)
    for x in cand_x:
        band = np.any(v_pipes_only[:, x - 2 : x + 3], axis=1)
        band = ndimage.binary_closing(band, structure=np.ones(7, dtype=bool))
        ys = np.where(band)[0]
        if len(ys) == 0:
            continue
        start = int(ys[0])
        prev = int(ys[0])
        for cur in ys[1:]:
            cur_i = int(cur)
            if cur_i - prev > 4:
                if prev - start >= 20:
                    v_intervals.append((x, start, prev))
                start = cur_i
            prev = cur_i
        if prev - start >= 20:
            v_intervals.append((x, start, prev))

    # 6. Build pixel graph nodes at endpoints, bends, junctions, unit ports, and crossings
    g = nx.DiGraph()
    for uid, u in units.items():
        g.add_node(uid, kind=u.kind, flow_lpm=u.flow_lpm)

    # Collect vertices along each H and V interval
    h_nodes: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(h_intervals))}
    v_nodes: dict[int, list[tuple[int, int]]] = {j: [] for j in range(len(v_intervals))}
    junctions_detected: list[tuple[int, int]] = []
    crossings_detected: list[tuple[int, int]] = []

    def vertex_name(pt: tuple[int, int]) -> str:
        return f"PX_{pt[0]}_{pt[1]}"

    # Connect unit ports touching H intervals
    unit_port_links: list[tuple[str, tuple[int, int]]] = []
    for i, (y, x0, x1) in enumerate(h_intervals):
        pt0 = (x0, y)
        pt1 = (x1, y)
        h_nodes[i].extend([pt0, pt1])
        for uid, u in units.items():
            bx0, by0, bx1, by1 = u.bbox
            if by0 <= y <= by1:
                if abs(x0 - bx1) <= 10:
                    unit_port_links.append((uid, pt0))
                if abs(x1 - bx0) <= 10:
                    unit_port_links.append((uid, pt1))

    for j, (x, y0, y1) in enumerate(v_intervals):
        v_nodes[j].extend([(x, y0), (x, y1)])

    # Intersections between H and V intervals
    for i, (hy, hx0, hx1) in enumerate(h_intervals):
        for j, (vx, vy0, vy1) in enumerate(v_intervals):
            if (hx0 - 6 <= vx <= hx1 + 6) and (vy0 - 6 <= hy <= vy1 + 6):
                # Snap to exact intersection (vx, hy)
                # Clamp if endpoint lies within 6px
                ix, iy = vx, hy
                h_interior = (hx0 + 10 < ix < hx1 - 10)
                v_interior = (vy0 + 10 < iy < vy1 - 10)

                if h_interior and v_interior:
                    # 4-way intersection: distinguish solder dot vs plain crossing / jump arc!
                    # A true solder dot (radius 7.5px) fills ALL 4 diagonals at ±5px, especially the bottom two
                    # (unlike a jump_arc whose semicircle sits only above the intersection).
                    top_diag = [
                        np.any(pipe_ink[max(0, iy - 6) : max(0, iy - 3), max(0, ix - 6) : max(0, ix - 3)]),
                        np.any(pipe_ink[max(0, iy - 6) : max(0, iy - 3), ix + 4 : ix + 7]),
                    ]
                    bot_diag = [
                        np.any(pipe_ink[iy + 4 : iy + 7, max(0, ix - 6) : max(0, ix - 3)]),
                        np.any(pipe_ink[iy + 4 : iy + 7, ix + 4 : ix + 7]),
                    ]
                    if sum(bot_diag) == 2 and sum(top_diag) >= 1:
                        # Connected 4-way junction dot!
                        pt = (ix, iy)
                        h_nodes[i].append(pt)
                        v_nodes[j].append(pt)
                        junctions_detected.append(pt)
                    else:
                        # Non-connecting cross-over! Keep H and V completely separate!
                        crossings_detected.append((ix, iy))
                else:
                    # T-junction or L-bend: MUST connect H and V at snapped point!
                    pt = (ix, iy)
                    # Replace nearby endpoint within 8px so there isn't a tiny duplicate stub
                    h_nodes[i] = [pt if abs(p[0] - ix) <= 8 else p for p in h_nodes[i]] + [pt]
                    v_nodes[j] = [pt if abs(p[1] - iy) <= 8 else p for p in v_nodes[j]] + [pt]
                    if h_interior or v_interior:
                        junctions_detected.append(pt)

    # Snap valve and check centers onto their respective interval node lists so segments carry symbols cleanly
    def add_seg_edge(p_a: tuple[int, int], p_b: tuple[int, int]) -> None:
        if p_a == p_b:
            return
        na = vertex_name(p_a)
        nb = vertex_name(p_b)
        g.add_node(na, kind="pixel_pt")
        g.add_node(nb, kind="pixel_pt")

        # Find valves and check valves lying on segment [p_a, p_b]
        x_min, x_max = min(p_a[0], p_b[0]), max(p_a[0], p_b[0])
        y_min, y_max = min(p_a[1], p_b[1]), max(p_a[1], p_b[1])

        seg_valves: list[PixelValve] = []
        for v in valves.values():
            if x_min - 6 <= v.cx <= x_max + 6 and y_min - 6 <= v.cy <= y_max + 6:
                # Confirm axis alignment
                if p_a[1] == p_b[1] and abs(v.cy - p_a[1]) <= 6:
                    seg_valves.append(v)
                elif p_a[0] == p_b[0] and abs(v.cx - p_a[0]) <= 6:
                    seg_valves.append(v)

        if any(not v.is_open for v in seg_valves):
            pass  # Still record valves metadata; closed edge is omitted unless toggled in hypothetical cut!

        seg_checks: list[PixelCheck] = []
        for c in checks.values():
            if x_min - 6 <= c.cx <= x_max + 6 and y_min - 6 <= c.cy <= y_max + 6:
                if p_a[1] == p_b[1] and abs(c.cy - p_a[1]) <= 6:
                    seg_checks.append(c)
                elif p_a[0] == p_b[0] and abs(c.cx - p_a[0]) <= 6:
                    seg_checks.append(c)

        # Determine directional flow permissions
        dx = p_b[0] - p_a[0]
        dy = p_b[1] - p_a[1]
        ab_dir = "E" if dx > 0 else ("W" if dx < 0 else ("S" if dy > 0 else "N"))
        opp = {"E": "W", "W": "E", "S": "N", "N": "S"}
        ba_dir = opp[ab_dir]

        allow_ab = all(c.direction == ab_dir for c in seg_checks)
        allow_ba = all(c.direction == ba_dir for c in seg_checks)
        v_ids = [v.valve_id for v in seg_valves]
        all_open = all(v.is_open for v in seg_valves)

        meta = {
            "u": na,
            "v": nb,
            "valves": v_ids,
            "all_open": all_open,
            "checks": [(c.check_id, c.direction) for c in seg_checks],
            "allow_uv": allow_ab,
            "allow_vu": allow_ba,
        }
        all_edges_meta.append(meta)

        if all_open:
            if allow_ab:
                g.add_edge(na, nb, valves=v_ids)
            if allow_ba:
                g.add_edge(nb, na, valves=v_ids)

    all_edges_meta: list[dict[str, Any]] = []

    for i in range(len(h_intervals)):
        pts = sorted(set(h_nodes[i]), key=lambda p: p[0])
        for pa, pb in zip(pts[:-1], pts[1:]):
            add_seg_edge(pa, pb)

    for j in range(len(v_intervals)):
        pts = sorted(set(v_nodes[j]), key=lambda p: p[1])
        for pa, pb in zip(pts[:-1], pts[1:]):
            add_seg_edge(pa, pb)

    # Link Unit Nodes to their connected pixel port points
    for uid, pt in unit_port_links:
        p_name = vertex_name(pt)
        if p_name in g:
            g.add_edge(uid, p_name, valves=[])
            g.add_edge(p_name, uid, valves=[])
            all_edges_meta.append(
                {
                    "u": uid,
                    "v": p_name,
                    "valves": [],
                    "all_open": True,
                    "checks": [],
                    "allow_uv": True,
                    "allow_vu": True,
                }
            )

    return PixelGraph(
        units=units,
        valves=valves,
        checks=checks,
        junctions=sorted(set(junctions_detected)),
        crossings=sorted(set(crossings_detected)),
        graph=g,
        all_edges_meta=all_edges_meta,
    )


def _rebuild_graph_with_override(
    pg: PixelGraph, force_closed_valves: set[str] | None = None
) -> nx.DiGraph:
    closed_set = force_closed_valves or set()
    g = nx.DiGraph()
    for n, d in pg.graph.nodes(data=True):
        g.add_node(n, **d)
    for meta in pg.all_edges_meta:
        blocked = (not meta["all_open"]) or any(vid in closed_set for vid in meta["valves"])
        if blocked:
            continue
        if meta["allow_uv"]:
            g.add_edge(meta["u"], meta["v"])
        if meta["allow_vu"]:
            g.add_edge(meta["v"], meta["u"])
    return g


def _bfs(g: nx.DiGraph, start: str) -> set[str]:
    if start not in g:
        return set()
    seen = {start}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in g.successors(cur):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen


def solve_from_pixels(
    png_path: str | Path,
    skill: str,
    params: dict[str, Any],
) -> tuple[str, PixelGraph]:
    """Solve any PipingFlow task strictly from PNG pixels and public question parameters."""
    pg = extract_graph_from_pixels(png_path)
    sinks = sorted(uid for uid, u in pg.units.items() if u.kind == "sink")
    sources = {uid: u for uid, u in pg.units.items() if u.kind == "source"}

    if skill == "reachable_sinks":
        vis = _bfs(pg.graph, params["source_id"])
        reached = sorted(s for s in sinks if s in vis)
        return (", ".join(reached) if reached else "NONE"), pg

    if skill == "cross_contamination":
        vis = _bfs(pg.graph, params["source_id"])
        return ("YES" if params["target_id"] in vis else "NO"), pg

    if skill == "valve_isolation_min":
        src = params["source_id"]
        tgt = params["target_id"]
        prot = params.get("protect_id")
        if tgt not in _bfs(pg.graph, src):
            return "ALREADY_ISOLATED", pg
        open_vs = sorted(vid for vid, v in pg.valves.items() if v.is_open)
        for k in range(1, min(4, len(open_vs) + 1)):
            hits: list[list[str]] = []
            for combo in combinations(open_vs, k):
                g_cut = _rebuild_graph_with_override(pg, set(combo))
                vis = _bfs(g_cut, src)
                if tgt not in vis and (prot is None or prot in vis):
                    hits.append(sorted(combo))
            if hits:
                if len(hits) != 1:
                    raise ValueError(f"Pixel witness found {len(hits)} min cuts")
                return ", ".join(hits[0]), pg
        raise ValueError("Pixel witness found no min cut")

    if skill == "fault_impact_flow":
        g_fault = _rebuild_graph_with_override(pg, set(params["fault_valves"]))
        tgt = params["target_id"]
        total = 0
        for sid, u in sorted(sources.items()):
            vis = _bfs(g_fault, sid)
            rs = [s for s in sinks if s in vis]
            if rs and tgt in rs:
                total += u.flow_lpm // len(rs)
        return str(total), pg

    if skill == "single_point_bottleneck":
        src = params["source_id"]
        tgt = params["target_id"]
        hits: list[str] = []
        for vid in params["candidate_valves"]:
            g_cut = _rebuild_graph_with_override(pg, {vid})
            if tgt not in _bfs(g_cut, src):
                hits.append(vid)
        if len(hits) > 1:
            raise ValueError(f"Pixel witness found multiple bottlenecks: {hits}")
        return (hits[0] if len(hits) == 1 else "NONE"), pg

    raise ValueError(f"Unknown skill: {skill}")


def format_c3_oracle_state(pg: PixelGraph) -> str:
    """Format pixel-extracted topology as clean structured text for C3 perception-vs-reasoning eval."""
    lines = ["STRUCTURED P&ID STATE (EXTRACTED FROM IMAGE):"]
    srcs = sorted((uid, u.flow_lpm) for uid, u in pg.units.items() if u.kind == "source")
    sinks = sorted(uid for uid, u in pg.units.items() if u.kind == "sink")
    lines.append("Feed Headers: " + ", ".join(f"{uid} ({lpm} LPM)" for uid, lpm in srcs))
    lines.append("Tanks: " + ", ".join(sinks))

    # Condense PX_* nodes into clean readable N-1..N-k labels while exposing exact valve/check edges
    px_nodes = sorted(n for n in pg.graph.nodes if str(n).startswith("PX_"))
    remap = {n: f"N-{i}" for i, n in enumerate(px_nodes, start=1)}
    def nm(n: str) -> str:
        return remap.get(n, n)

    lines.append("Pipe Segments:")
    for meta in pg.all_edges_meta:
        u = nm(meta["u"])
        v = nm(meta["v"])
        v_str = (
            " ".join(
                f"{vid}={'OPEN' if pg.valves[vid].is_open else 'CLOSED'}"
                for vid in meta["valves"]
            )
            if meta["valves"]
            else "NO_VALVE"
        )
        if meta["checks"]:
            c_str = " ".join(f"{cid}->{d}" for cid, d in meta["checks"])
            dir_str = (
                "u->v only"
                if (meta["allow_uv"] and not meta["allow_vu"])
                else ("v->u only" if (meta["allow_vu"] and not meta["allow_uv"]) else "bidirectional")
            )
            c_info = f" | check({c_str}, {dir_str})"
        else:
            c_info = ""
        lines.append(f"  - {u} <-> {v} [{v_str}{c_info}]")
    return "\n".join(lines)
