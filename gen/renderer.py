"""Deterministic 1600x1200 Matplotlib Agg renderer for PipingFlow ISA P&ID schematics."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

from gen.schema import CANVAS_H, CANVAS_W, SceneSpec


THEMES: dict[str, dict[str, Any]] = {
    "industrial_light": {
        "bg": "#FFFFFF",
        "ink": "#0F172A",
        "muted": "#475569",
        "pill_border": "#64748B",
        "source_fill": "#EBF3FC",
        "sink_fill": "#ECFDF5",
        "closed_fill_color": "#B91C1C",
        "closed_fill_mono": "#0F172A",
        "streams_color": ["#1E3A8A", "#0F766E", "#9A3412"],
        "streams_mono": ["#0F172A", "#0F172A", "#0F172A"],
        "header_bg": "#F8FAFC",
    },
    "blueprint_cad": {
        "bg": "#F4F8FC",
        "ink": "#0B2545",
        "muted": "#334E68",
        "pill_border": "#486581",
        "source_fill": "#DCEBFA",
        "sink_fill": "#E0F2FE",
        "closed_fill_color": "#9B1C1C",
        "closed_fill_mono": "#0B2545",
        "streams_color": ["#0B2545", "#1D4E89", "#2B6CB0"],
        "streams_mono": ["#0B2545", "#0B2545", "#0B2545"],
        "header_bg": "#E6EFF8",
    },
}


@dataclass
class RenderMetadata:
    png_path: str
    width: int
    height: int
    text_bboxes: list[dict[str, Any]]
    probe_points: list[dict[str, Any]]


def _triangle_points(cx: int, cy: int, direction: str) -> list[tuple[float, float]]:
    if direction == "E":
        return [(cx - 10, cy - 9), (cx - 10, cy + 9), (cx + 11, cy)]
    if direction == "W":
        return [(cx + 10, cy - 9), (cx + 10, cy + 9), (cx - 11, cy)]
    if direction == "S":
        return [(cx - 9, cy - 10), (cx + 9, cy - 10), (cx, cy + 11)]
    if direction == "N":
        return [(cx - 9, cy + 10), (cx + 9, cy + 10), (cx, cy - 11)]
    raise ValueError(direction)


def _stop_bar_segment(cx: int, cy: int, direction: str) -> tuple[list[float], list[float]]:
    if direction == "E":
        return [cx + 12, cx + 12], [cy - 9, cy + 9]
    if direction == "W":
        return [cx - 12, cx - 12], [cy - 9, cy + 9]
    if direction == "S":
        return [cx - 9, cx + 9], [cy + 12, cy + 12]
    if direction == "N":
        return [cx - 9, cx + 9], [cy - 12, cy - 12]
    raise ValueError(direction)


def render_scene(
    scene: SceneSpec,
    out_png: str | Path,
    nuisance_kind: str | None = None,
) -> RenderMetadata:
    """Deterministically render SceneSpec to PNG and return exact pixel text/probe metadata."""
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pal = THEMES.get(scene.theme, THEMES["industrial_light"])
    bg = pal["bg"]
    ink = pal["ink"]
    is_mono = scene.pipe_palette == "monochrome"
    stream_colors = pal["streams_mono"] if is_mono else pal["streams_color"]
    closed_fill = pal["closed_fill_mono"] if is_mono else pal["closed_fill_color"]

    fig = plt.figure(figsize=(CANVAS_W / 100.0, CANVAS_H / 100.0), dpi=100, facecolor=bg)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=bg)
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)
    ax.set_axis_off()

    text_artists: list[tuple[str, Any, str]] = []
    probe_points: list[dict[str, Any]] = []

    # Outer engineering border (used as geometric frame anchor by pixel witness)
    ax.add_patch(
        mpatches.Rectangle(
            (24, 24),
            CANVAS_W - 48,
            CANVAS_H - 48,
            linewidth=2.5,
            edgecolor=ink,
            facecolor=bg,
            zorder=0,
        )
    )

    # Header block (y=24..108)
    ax.add_patch(
        mpatches.Rectangle(
            (24, 24),
            CANVAS_W - 48,
            84,
            linewidth=2.0,
            edgecolor=ink,
            facecolor=pal["header_bg"],
            zorder=1,
        )
    )
    t_hdr = ax.text(
        48,
        56,
        f"PROCESS FLOW & P&ID ISOLATION SCHEMATIC  |  {scene.sheet_code}",
        fontsize=15,
        fontweight="bold",
        fontfamily="DejaVu Sans Mono",
        color=ink,
        va="center",
        ha="left",
        zorder=5,
    )
    text_artists.append(("header_title", t_hdr, "frame"))
    t_sub = ax.text(
        48,
        85,
        "STD: ISA-5.1 / ISO 10628  |  SOLID DOT = CONNECTED JUNCTION  |  NO DOT / ARC = NON-CONNECTING CROSS-OVER",
        fontsize=10.5,
        fontfamily="DejaVu Sans Mono",
        color=pal["muted"],
        va="center",
        ha="left",
        zorder=5,
    )
    text_artists.append(("header_sub", t_sub, "frame"))
    t_tier = ax.text(
        CANVAS_W - 48,
        66,
        f"TIER {scene.tier}  |  SCALE: NTS",
        fontsize=12,
        fontweight="bold",
        fontfamily="DejaVu Sans Mono",
        color=ink,
        va="center",
        ha="right",
        zorder=5,
    )
    text_artists.append(("header_tier", t_tier, "frame"))

    # Footer Legend block (y=1060..1176)
    ax.add_patch(
        mpatches.Rectangle(
            (24, 1060),
            CANVAS_W - 48,
            116,
            linewidth=2.0,
            edgecolor=ink,
            facecolor=pal["header_bg"],
            zorder=1,
        )
    )
    _draw_legend(ax, pal, ink, closed_fill, text_artists)

    # Build lookup of crossings per edge so jump_arc can carve clean bridge hops
    jump_crossings_by_h: dict[str, list[tuple[int, int]]] = {}
    for cr in scene.crossings:
        if cr.style == "jump_arc":
            jump_crossings_by_h.setdefault(cr.horiz_edge_id, []).append((cr.px, cr.py))

    # 1. Draw all vertical pipe segments FIRST, then horizontal pipe segments (with jump arcs if Tier 1)
    for edge in scene.edges:
        col = stream_colors[edge.stream_idx % len(stream_colors)]
        pts = edge.points_px
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if x0 == x1:
                ax.plot([x0, x1], [y0, y1], color=col, linewidth=3.2, solid_capstyle="butt", zorder=2)

    for edge in scene.edges:
        col = stream_colors[edge.stream_idx % len(stream_colors)]
        pts = edge.points_px
        hops = sorted(jump_crossings_by_h.get(edge.edge_id, []), key=lambda p: p[0])
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if y0 == y1:
                xa, xb = min(x0, x1), max(x0, x1)
                row_hops = [hx for hx, hy in hops if hy == y0 and xa < hx < xb]
                if not row_hops:
                    ax.plot([xa, xb], [y0, y1], color=col, linewidth=3.2, solid_capstyle="butt", zorder=3)
                else:
                    cur_x = xa
                    r = 10.0
                    for hx in row_hops:
                        if hx - r > cur_x:
                            ax.plot([cur_x, hx - r], [y0, y0], color=col, linewidth=3.2, solid_capstyle="butt", zorder=3)
                        # Draw crisp semicircle bridge jumping cleanly OVER the continuous vertical pipe
                        theta = np.linspace(np.pi, 0.0, 25)
                        arc_x = hx + r * np.cos(theta)
                        arc_y = y0 - r * np.sin(theta)
                        ax.plot(arc_x, arc_y, color=col, linewidth=3.2, solid_capstyle="round", zorder=4)
                        cur_x = hx + r
                    if cur_x < xb:
                        ax.plot([cur_x, xb], [y0, y0], color=col, linewidth=3.2, solid_capstyle="butt", zorder=3)

    # 2. Draw T-junction / 4-way solder dots (only degree >= 3!)
    for j in scene.junctions:
        if j.degree >= 3:
            ax.add_patch(
                mpatches.Circle((j.px, j.py), radius=7.5, facecolor=ink, edgecolor=ink, linewidth=1.0, zorder=6)
            )
            probe_points.append({"kind": "junction_dot", "id": j.node_id, "px": j.px, "py": j.py, "expected_dark": True})

    # 3. Draw Unit Boxes (Sources + Sinks) and source outlet pumps
    for u in scene.units:
        fill = pal["source_fill"] if u.kind == "source" else pal["sink_fill"]
        x0 = u.px - u.width / 2.0
        y0 = u.py - u.height / 2.0
        ax.add_patch(
            mpatches.Rectangle(
                (x0, y0),
                u.width,
                u.height,
                linewidth=2.4,
                edgecolor=ink,
                facecolor=fill,
                zorder=7,
            )
        )
        if u.kind == "source":
            t1 = ax.text(
                u.px,
                u.py - 10,
                u.node_id,
                fontsize=12.5,
                fontweight="bold",
                fontfamily="DejaVu Sans Mono",
                color=ink,
                va="center",
                ha="center",
                zorder=8,
            )
            t2 = ax.text(
                u.px,
                u.py + 12,
                f"{u.flow_lpm} LPM",
                fontsize=10.5,
                fontweight="bold",
                fontfamily="DejaVu Sans Mono",
                color=ink,
                va="center",
                ha="center",
                zorder=8,
            )
            text_artists.append((f"unit_{u.node_id}_id", t1, "viewport"))
            text_artists.append((f"unit_{u.node_id}_flow", t2, "viewport"))
            # Small ISA pump circle at stem x = u.px + 80
            pmp_x, pmp_y = u.px + 80, u.py
            ax.add_patch(
                mpatches.Circle((pmp_x, pmp_y), radius=12, facecolor=bg, edgecolor=ink, linewidth=2.0, zorder=7)
            )
            ax.add_patch(
                mpatches.Polygon(
                    [(pmp_x - 5, pmp_y - 6), (pmp_x - 5, pmp_y + 6), (pmp_x + 7, pmp_y)],
                    closed=True,
                    facecolor=ink,
                    edgecolor=ink,
                    zorder=8,
                )
            )
        else:
            t1 = ax.text(
                u.px,
                u.py,
                u.node_id,
                fontsize=13.5,
                fontweight="bold",
                fontfamily="DejaVu Sans Mono",
                color=ink,
                va="center",
                ha="center",
                zorder=8,
            )
            text_artists.append((f"unit_{u.node_id}_id", t1, "viewport"))
        probe_points.append({"kind": "unit_box", "id": u.node_id, "px": u.px, "py": u.py, "expected_dark": False})

    # 4. Draw Gate/Ball Bowtie Valves and Tag Pills
    for v in scene.valves:
        if v.orientation == "H":
            ax.add_patch(mpatches.Rectangle((v.px - 16, v.py - 11), 32, 22, facecolor=bg, edgecolor="none", zorder=6))
            p_left = [(v.px - 15, v.py - 10), (v.px - 15, v.py + 10), (v.px, v.py)]
            p_right = [(v.px + 15, v.py - 10), (v.px + 15, v.py + 10), (v.px, v.py)]
        else:
            ax.add_patch(mpatches.Rectangle((v.px - 11, v.py - 16), 22, 32, facecolor=bg, edgecolor="none", zorder=6))
            p_left = [(v.px - 10, v.py - 15), (v.px + 10, v.py - 15), (v.px, v.py)]
            p_right = [(v.px - 10, v.py + 15), (v.px + 10, v.py + 15), (v.px, v.py)]

        v_face = bg if v.is_open else closed_fill
        ax.add_patch(mpatches.Polygon(p_left, closed=True, facecolor=v_face, edgecolor=ink, linewidth=2.2, zorder=8))
        ax.add_patch(mpatches.Polygon(p_right, closed=True, facecolor=v_face, edgecolor=ink, linewidth=2.2, zorder=8))

        # Interior probe point inside one triangle wing
        probe_dx = -8 if v.orientation == "H" else 0
        probe_dy = 0 if v.orientation == "H" else -8
        probe_points.append(
            {
                "kind": "valve",
                "id": v.valve_id,
                "px": v.px + probe_dx,
                "py": v.py + probe_dy,
                "expected_open": v.is_open,
            }
        )

        # Tag pill
        _draw_tag_pill(ax, v.tag_px, v.tag_py, v.valve_id, bg, ink, pal["pill_border"], text_artists)

    # 5. Draw Check Valves and Tag Pills
    for c in scene.checks:
        ax.add_patch(mpatches.Rectangle((c.px - 14, c.py - 14), 28, 28, facecolor=bg, edgecolor="none", zorder=6))
        tri = _triangle_points(c.px, c.py, c.direction)
        ax.add_patch(mpatches.Polygon(tri, closed=True, facecolor=ink, edgecolor=ink, linewidth=1.8, zorder=8))
        sbx, sby = _stop_bar_segment(c.px, c.py, c.direction)
        ax.plot(sbx, sby, color=ink, linewidth=3.0, solid_capstyle="butt", zorder=8)
        _draw_tag_pill(ax, c.tag_px, c.tag_py, c.check_id, bg, ink, pal["pill_border"], text_artists)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.canvas.get_width_height()

    text_bboxes: list[dict[str, Any]] = []
    for label_id, artist, region in text_artists:
        bbox = artist.get_window_extent(renderer=renderer)
        # Convert matplotlib display coordinates (bottom-left origin) -> top-left pixel coords
        x0 = float(bbox.x0)
        x1 = float(bbox.x1)
        y0 = float(h_px - bbox.y1)
        y1 = float(h_px - bbox.y0)
        text_bboxes.append(
            {
                "id": label_id,
                "region": region,
                "x0": round(x0, 2),
                "y0": round(y0, 2),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "height_px": round(y1 - y0, 2),
                "width_px": round(x1 - x0, 2),
            }
        )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, metadata={"Software": None})
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    if nuisance_kind == "nuisance_border":
        pad = 36
        padded = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (255, 255, 255))
        padded.paste(img, (pad, pad))
        padded.save(out_path, format="PNG")
    elif nuisance_kind == "nuisance_jpeg":
        jbuf = io.BytesIO()
        img.save(jbuf, format="JPEG", quality=75)
        jbuf.seek(0)
        Image.open(jbuf).convert("RGB").save(out_path, format="PNG")
    else:
        img.save(out_path, format="PNG")

    final_w, final_h = Image.open(out_path).size
    return RenderMetadata(
        png_path=str(out_path),
        width=final_w,
        height=final_h,
        text_bboxes=text_bboxes,
        probe_points=probe_points,
    )


def _draw_tag_pill(
    ax: Any,
    tx: int,
    ty: int,
    label: str,
    bg: str,
    ink: str,
    border: str,
    text_artists: list[tuple[str, Any, str]],
) -> None:
    pw, ph = 52, 22
    ax.add_patch(
        mpatches.Rectangle(
            (tx - pw / 2.0, ty - ph / 2.0),
            pw,
            ph,
            linewidth=1.3,
            edgecolor=border,
            facecolor=bg,
            zorder=9,
        )
    )
    t = ax.text(
        tx,
        ty + 0.5,
        label,
        fontsize=10.5,
        fontweight="bold",
        fontfamily="DejaVu Sans Mono",
        color=ink,
        va="center",
        ha="center",
        zorder=10,
    )
    text_artists.append((f"tag_{label}", t, "viewport"))


def _draw_legend(
    ax: Any,
    pal: dict[str, Any],
    ink: str,
    closed_fill: str,
    text_artists: list[tuple[str, Any, str]],
) -> None:
    bg = pal["bg"]
    items_x = [85, 330, 585, 860, 1140, 1385]
    cy = 1118

    # 1. Open valve
    vx = items_x[0]
    ax.add_patch(mpatches.Polygon([(vx - 14, cy - 9), (vx - 14, cy + 9), (vx, cy)], closed=True, facecolor=bg, edgecolor=ink, linewidth=2.0, zorder=4))
    ax.add_patch(mpatches.Polygon([(vx + 14, cy - 9), (vx + 14, cy + 9), (vx, cy)], closed=True, facecolor=bg, edgecolor=ink, linewidth=2.0, zorder=4))
    t = ax.text(vx + 24, cy, "OPEN VALVE", fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans Mono", color=ink, va="center", ha="left", zorder=4)
    text_artists.append(("leg_open", t, "legend"))

    # 2. Closed valve
    vx = items_x[1]
    ax.add_patch(mpatches.Polygon([(vx - 14, cy - 9), (vx - 14, cy + 9), (vx, cy)], closed=True, facecolor=closed_fill, edgecolor=ink, linewidth=2.0, zorder=4))
    ax.add_patch(mpatches.Polygon([(vx + 14, cy - 9), (vx + 14, cy + 9), (vx, cy)], closed=True, facecolor=closed_fill, edgecolor=ink, linewidth=2.0, zorder=4))
    t = ax.text(vx + 24, cy, "CLOSED VALVE", fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans Mono", color=ink, va="center", ha="left", zorder=4)
    text_artists.append(("leg_closed", t, "legend"))

    # 3. Check valve
    vx = items_x[2]
    ax.plot([vx - 20, vx + 20], [cy, cy], color=ink, linewidth=2.5, zorder=3)
    ax.add_patch(mpatches.Polygon([(vx - 9, cy - 8), (vx - 9, cy + 8), (vx + 10, cy)], closed=True, facecolor=ink, edgecolor=ink, zorder=4))
    ax.plot([vx + 11, vx + 11], [cy - 8, cy + 8], color=ink, linewidth=2.5, zorder=4)
    t = ax.text(vx + 30, cy, "CHECK VALVE (DIR)", fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans Mono", color=ink, va="center", ha="left", zorder=4)
    text_artists.append(("leg_check", t, "legend"))

    # 4. Junction dot
    vx = items_x[3]
    ax.plot([vx - 18, vx + 18], [cy, cy], color=ink, linewidth=2.5, zorder=3)
    ax.plot([vx, vx], [cy - 14, cy + 14], color=ink, linewidth=2.5, zorder=3)
    ax.add_patch(mpatches.Circle((vx, cy), radius=6.5, facecolor=ink, edgecolor=ink, zorder=4))
    t = ax.text(vx + 28, cy, "T-JUNCTION (DOT)", fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans Mono", color=ink, va="center", ha="left", zorder=4)
    text_artists.append(("leg_dot", t, "legend"))

    # 5. Plain Cross-over
    vx = items_x[4]
    ax.plot([vx - 18, vx + 18], [cy, cy], color=ink, linewidth=2.5, zorder=3)
    ax.plot([vx, vx], [cy - 14, cy + 14], color=ink, linewidth=2.5, zorder=3)
    t = ax.text(vx + 28, cy, "CROSS-OVER (NO DOT)", fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans Mono", color=ink, va="center", ha="left", zorder=4)
    text_artists.append(("leg_cross", t, "legend"))

    # 6. Pump
    vx = items_x[5]
    ax.add_patch(mpatches.Circle((vx, cy), radius=11, facecolor=bg, edgecolor=ink, linewidth=2.0, zorder=4))
    ax.add_patch(mpatches.Polygon([(vx - 4, cy - 5), (vx - 4, cy + 5), (vx + 6, cy)], closed=True, facecolor=ink, edgecolor=ink, zorder=4))
    t = ax.text(vx + 20, cy, "FEED PUMP", fontsize=10.5, fontweight="bold", fontfamily="DejaVu Sans Mono", color=ink, va="center", ha="left", zorder=4)
    text_artists.append(("leg_pump", t, "legend"))
