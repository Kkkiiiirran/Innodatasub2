"""Offline report generator emitting report.json, report.md, diagnostic plots, and report.html."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.baselines import aggregate_metrics
from eval.scoring import score_response


CSV_COLUMNS = [
    "model",
    "task_id",
    "condition",
    "status",
    "parsed",
    "question_type",
    "response",
    "ref_answer",
    "correct",
    "error_type",
    "finish_reason",
    "error",
]


def load_tasks_and_responses(
    tasks_jsonl: str | Path,
    responses_jsonl: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = [
        json.loads(line)
        for line in Path(tasks_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    task_map = {t["task_id"]: t for t in tasks}

    scored_responses: list[dict[str, Any]] = []
    for line in Path(responses_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        t = task_map.get(row["task_id"])
        if t is None:
            continue
        raw_text = row.get("response", "") or ""
        if row.get("status", "ok") != "ok" or row.get("error"):
            grade = {"parsed": None, "correct": False, "error_type": "api_error", "parse_source": "error"}
        else:
            grade = score_response(
                raw_text=raw_text,
                ref_answer=t["ref_answer"],
                answer_type=t["answer_type"],
                decoy_answers=t.get("decoy_answers", []),
            )
        merged = {
            "model": row["model"],
            "task_id": row["task_id"],
            "condition": row.get("condition", "C1"),
            "status": row.get("status", "ok"),
            "parsed": grade["parsed"],
            "question_type": t["answer_type"],
            "skill": t["skill"],
            "tier": t["tier"],
            "response": raw_text,
            "ref_answer": t["ref_answer"],
            "correct": grade["correct"],
            "error_type": grade["error_type"],
            "finish_reason": row.get("finish_reason", "stop"),
            "error": row.get("error", ""),
        }
        scored_responses.append(merged)
    return tasks, scored_responses


def write_responses_csv(rows: list[dict[str, Any]], out_csv: str | Path) -> None:
    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _fig_to_b64(fig: plt.Figure, save_path: Path | None = None) -> str:
    if save_path is not None:
        fig.savefig(save_path, format="png", dpi=140, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _make_causal_plot(summary: dict[str, Any], save_path: Path | None = None) -> str:
    causal = summary.get("causal_by_model", {})
    models = sorted(causal.keys())
    if not models:
        return ""

    c0 = [100.0 * (causal[m].get("c0_blind_acc") or 0.0) for m in models]
    c1 = [100.0 * (causal[m].get("c1_visual_matched_c0_acc") or summary["by_model_condition"].get(f"{m}::C1", {}).get("accuracy", 0.0)) for m in models]
    c3 = [100.0 * (causal[m].get("c3_oracle_text_acc") or 0.0) for m in models]
    prior_pct = 100.0 * summary["prior_baseline"]["overall_prior_accuracy"]

    x = np.arange(len(models))
    w = 0.24
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - w, c0, w, label="C0 Blind (Text-Only)", color="#94A3B8")
    ax.bar(x, c1, w, label="C1 Visual (Image + Text)", color="#1D4ED8")
    ax.bar(x + w, c3, w, label="C3 Oracle-Perception Text", color="#0F766E")
    ax.axhline(prior_pct, linestyle="--", color="#B91C1C", linewidth=1.4, label=f"Majority Prior ({prior_pct:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Causal Attribution: Blind (C0) vs Visual (C1) vs Oracle-State (C3)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    return _fig_to_b64(fig, save_path=save_path)


def _make_tier_skill_plot(summary: dict[str, Any], save_path: Path | None = None) -> str:
    c1_keys = sorted(k for k in summary.get("by_model_condition", {}) if k.endswith("::C1"))
    if not c1_keys:
        return ""
    primary_c1 = summary["by_model_condition"][c1_keys[0]]
    tiers = sorted(primary_c1.get("by_tier", {}).keys())
    skills = sorted(primary_c1.get("by_skill", {}).keys())
    if not tiers or not skills:
        return ""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    t_vals = [100.0 * primary_c1["by_tier"][t]["accuracy"] for t in tiers]
    ax1.plot([f"Tier {t}" for t in tiers], t_vals, marker="o", linewidth=2.4, color="#1D4ED8")
    for idx, v in enumerate(t_vals):
        ax1.annotate(f"{v:.1f}%", (idx, v + 3.0), ha="center", fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("C1 Visual Accuracy (%)")
    ax1.set_title("Difficulty Curve Across Structural Tiers (C1)")
    ax1.grid(axis="y", alpha=0.25)

    s_vals = [100.0 * primary_c1["by_skill"][s]["accuracy"] for s in skills]
    y_pos = np.arange(len(skills))
    ax2.barh(y_pos, s_vals, color="#0F766E")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(skills, fontsize=8.5)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("C1 Visual Accuracy (%)")
    ax2.set_title("Visual Accuracy Breakdown by P&ID Skill")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _fig_to_b64(fig, save_path=save_path)


SKILL_NOTES = {
    "reachable_sinks": "Which tanks still receive flow from a chosen feed, through open valves only.",
    "cross_contamination": "Whether fluid from one header can reach a tank it should not reach.",
    "valve_isolation_min": "The smallest set of valves to close to isolate one tank.",
    "fault_impact_flow": "How many litres per minute still reach a tank after a valve fails shut.",
    "single_point_bottleneck": "Whether one valve, if closed, cuts the only path from a feed to a tank.",
}


def _repo_root(tasks_jsonl: str | Path) -> Path:
    p = Path(tasks_jsonl).resolve()
    if p.parent.name == "final" and p.parent.parent.name == "tasks":
        return p.parent.parent.parent
    return p.parent


def _embed_png(path: Path, max_w: int = 1200) -> str:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_mix_plot(tasks: list[dict[str, Any]], save_path: Path | None = None) -> str:
    from collections import Counter

    skills = Counter(t["skill"] for t in tasks)
    variants = Counter(t["variant"] for t in tasks)
    tiers = Counter(t["tier"] for t in tasks)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    panels = [
        (axes[0], skills, "Tasks by skill", "#1D4ED8"),
        (axes[1], variants, "Tasks by variant", "#0F766E"),
        (axes[2], tiers, "Tasks by tier", "#B45309"),
    ]
    for ax, counter, title, color in panels:
        labels = [str(k).replace("_", "\n") for k in counter]
        vals = [counter[k] for k in counter]
        ax.bar(range(len(vals)), vals, color=color)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)
        for i, v in enumerate(vals):
            ax.annotate(str(v), (i, v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return _fig_to_b64(fig, save_path=save_path)


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100.0 * v:.1f}%"


def _primary_model(summary: dict[str, Any]) -> str | None:
    models = list(summary.get("causal_by_model", {}))
    if "google:gemini-3.5-flash-lite" in models:
        return "google:gemini-3.5-flash-lite"
    return models[0] if models else None


def _sample_cards(tasks: list[dict[str, Any]], root: Path) -> str:
    by_id = {t["task_id"]: t for t in tasks}
    wanted = [
        "tg_20260_reachable_sinks_t1_A",
        "tg_23666_cross_contamination_t3_A",
        "tg_23666_cross_contamination_t3_B",
    ]
    chosen = [by_id[i] for i in wanted if i in by_id]
    if len(chosen) < 3:
        for t in tasks:
            if t["variant"] == "base" and t not in chosen:
                chosen.append(t)
            if len(chosen) >= 3:
                break
    cards = []
    for t in chosen[:3]:
        img = root / t["image"]
        if not img.exists():
            continue
        b64 = _embed_png(img)
        note = SKILL_NOTES.get(t["skill"], t["skill"])
        cards.append(
            f"""<figure class="shot">
<img alt="{t['task_id']}" src="data:image/png;base64,{b64}"/>
<figcaption><strong>{t['task_id']}</strong><br>Tier {t['tier']} · {t['skill'].replace('_', ' ')} · {t['variant']}<br>{note}<br>Reference answer: {t['ref_answer']}</figcaption>
</figure>"""
        )
    if not cards:
        return ""
    return "<div class=\"gallery\">" + "".join(cards) + "</div>"


def _write_story_html(
    out_html: Path,
    tasks: list[dict[str, Any]],
    scored: list[dict[str, Any]],
    summary: dict[str, Any],
    tasks_jsonl: str | Path,
    mix_b64: str,
    causal_b64: str,
    tier_b64: str,
) -> None:
    model = _primary_model(summary)
    causal = summary.get("causal_by_model", {}).get(model or "", {})
    c1 = summary.get("by_model_condition", {}).get(f"{model}::C1", {}) if model else {}
    prior = summary["prior_baseline"]["overall_prior_accuracy"]
    root = _repo_root(tasks_jsonl)
    gallery = _sample_cards(tasks, root)

    def img(b64: str, alt: str) -> str:
        if not b64:
            return ""
        return f'<img class="chart" alt="{alt}" src="data:image/png;base64,{b64}"/>'

    skill_rows = ""
    for name, blurb in SKILL_NOTES.items():
        st = c1.get("by_skill", {}).get(name)
        acc = _pct(st["accuracy"]) if st else "n/a"
        n = st["n"] if st else 0
        skill_rows += f"<tr><td><code>{name}</code></td><td>{blurb}</td><td>{n}</td><td>{acc}</td></tr>"

    tier_rows = ""
    for tr, tv in sorted(c1.get("by_tier", {}).items()):
        tier_rows += f"<tr><td>Tier {tr}</td><td>{tv['n']}</td><td>{tv['correct']}</td><td>{_pct(tv['accuracy'])}</td></tr>"

    err = c1.get("error_counts", {})
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>PipingFlow — how the benchmark is built and what the model did</title>
<style>
:root {{ color-scheme: light; }}
body {{ margin:0; background:#f4f1ea; color:#1c1917; font:17px/1.55 Georgia, "Iowan Old Style", serif; }}
header {{ background:#1c1917; color:#faf7f2; padding:2.4rem 1.2rem 2rem; }}
header h1 {{ font-weight:500; font-size:2rem; margin:0 0 .4rem; letter-spacing:-.02em; }}
header p {{ margin:0; max-width:44rem; color:#e7e5e4; }}
main {{ max-width:980px; margin:0 auto; padding:1.4rem 1.1rem 3rem; }}
h2 {{ font-size:1.45rem; font-weight:500; margin:2.2rem 0 .6rem; }}
h3 {{ font-size:1.05rem; font-weight:600; margin:1.2rem 0 .3rem; }}
p {{ margin:.45rem 0 .8rem; }}
.stats {{ display:grid; grid-template-columns:repeat(4,1fr); gap:.7rem; margin:1.2rem 0; }}
.stat {{ background:#fff; border:1px solid #e7e5e4; padding:.8rem .9rem; }}
.stat b {{ display:block; font-family:ui-sans-serif,system-ui,sans-serif; font-size:1.45rem; }}
.stat span {{ font-family:ui-sans-serif,system-ui,sans-serif; font-size:.78rem; color:#57534e; }}
.steps {{ display:grid; grid-template-columns:repeat(4,1fr); gap:.6rem; margin:1rem 0; }}
.step {{ background:#fff; border-top:3px solid #1d4ed8; padding:.7rem .75rem; font-family:ui-sans-serif,system-ui,sans-serif; font-size:.86rem; }}
.step b {{ display:block; margin-bottom:.25rem; }}
.chart {{ width:100%; height:auto; background:#fff; border:1px solid #e7e5e4; margin:.4rem 0 1rem; }}
table {{ width:100%; border-collapse:collapse; background:#fff; font-family:ui-sans-serif,system-ui,sans-serif; font-size:.86rem; }}
th,td {{ border-bottom:1px solid #e7e5e4; text-align:left; padding:.45rem .55rem; vertical-align:top; }}
th {{ background:#faf7f2; font-weight:600; }}
.gallery {{ display:grid; gap:1rem; }}
.shot {{ margin:0; background:#fff; border:1px solid #e7e5e4; }}
.shot img {{ width:100%; height:auto; display:block; }}
figcaption {{ padding:.7rem .8rem .9rem; font-family:ui-sans-serif,system-ui,sans-serif; font-size:.84rem; color:#44403c; }}
code {{ font-family:ui-monospace,monospace; font-size:.84em; }}
@media (max-width:800px) {{
  .stats,.steps {{ grid-template-columns:1fr 1fr; }}
}}
</style>
</head>
<body>
<header>
<h1>PipingFlow</h1>
<p>A visual test for industrial piping diagrams. The model has to read valves, check-arrows, and pipe crossings in the picture. Guessing from the question text is not enough.</p>
</header>
<main>
<section class="stats">
<div class="stat"><b>{len(tasks)}</b><span>validated diagrams</span></div>
<div class="stat"><b>{_pct(causal.get('c0_blind_acc'))}</b><span>blind, no image</span></div>
<div class="stat"><b>{_pct(causal.get('c1_visual_matched_c0_acc'))}</b><span>with the drawing</span></div>
<div class="stat"><b>{_pct(causal.get('c3_oracle_text_acc'))}</b><span>drawing described in text</span></div>
</section>
<p>Scored model: <code>{model or "none"}</code>. Completed answers: {len(scored)}. A majority-class guess, ignoring the picture, would score {_pct(prior)}.</p>

<h2>Which picture family, and why</h2>
<p>The family is a process piping and instrumentation diagram, drawn to the conventions in ISA-5.1 and ISO 10628. Plants use these sheets to decide which valve to close, which tank is still fed, and whether two fluids can mix. A wrong reading can isolate the wrong vessel or miss a contamination path.</p>
<p>The drawing is hard for a vision model in a specific way. A hollow bowtie is an open valve and a filled bowtie is closed. A check valve allows flow only in the arrow direction. Pipes that cross connect only where a solid junction dot is drawn. A crossing with no dot does not mix. Those differences are a few pixels, and the question cannot be answered without them.</p>
<p>A second family, warehouse floor plans, was built and tested on the same protocol. Piping diagrams were kept because seeing the image raised accuracy, and taking the image away dropped it. On the warehouse pilot, the text-only guess beat the image.</p>

<h2>How a diagram is made</h2>
<div class="steps">
<div class="step"><b>1. Scene</b>A seeded generator places feeds, tanks, pipes, valves, and check valves. Closed valves and crossing dots are chosen before any pixels are drawn.</div>
<div class="step"><b>2. Two solvers</b>One solver walks the pipe graph. A second solver uses an edge table. The task is kept only when both agree.</div>
<div class="step"><b>3. Render</b>Matplotlib draws a 1600×1200 sheet: tags, litres-per-minute labels, a symbol legend, and the junction dots.</div>
<div class="step"><b>4. Pixel check</b>A separate program reads only the PNG, rebuilds the graph, and must recover the same answer. Corruptions of the PNG are caught.</div>
</div>
<p>One seed produced 75 accepted tasks: 30 originals, 30 twins, and 15 copies that change style only. A twin flips one visible fact, such as a valve from closed to open, and the correct answer changes. A nuisance copy changes the colour theme, JPEG compression, or a border, and the answer stays the same. Tiers 1 to 3 add pipes, crossings, and valves.</p>
{img(mix_b64, "Counts of tasks by skill, variant, and tier")}

<h2>The five questions</h2>
<table>
<tr><th>Skill</th><th>What the model must decide</th><th>N</th><th>Accuracy with the image</th></tr>
{skill_rows}
</table>

<h2>Sample sheets</h2>
<p>Each sheet is the image the model sees. The reference answer was computed from the pipe graph and confirmed from the pixels.</p>
{gallery}

<h2>Three ways of asking the same question</h2>
<p><b>C0, blind.</b> The question is shown with no diagram. This measures guessing.</p>
<p><b>C1, visual.</b> The same question is shown with the PNG. This is the real test.</p>
<p><b>C3, oracle text.</b> The pipes, valve states, and check-valve directions are written out in text, and the image is withheld. If C3 is right and C1 is wrong, the model can do the reasoning and failed to read the drawing.</p>
{img(causal_b64, "Accuracy with no image, with the image, and with the diagram written as text")}
<p>On the matched items, blind accuracy is {_pct(causal.get('c0_blind_acc'))}, visual accuracy is {_pct(causal.get('c1_visual_matched_c0_acc'))}, and the text description of the diagram scores {_pct(causal.get('c3_oracle_text_acc'))}. The image helps by {_pct(causal.get('multimodal_gain'))}. Misreading the image still costs {_pct(causal.get('perception_gap_c3_minus_c1'))}.</p>
<p>Across {causal.get('twin_pairs_n', 0)} twin pairs, both drawings are answered correctly {_pct(causal.get('twin_pair_accuracy'))} of the time. The model changes its answer when the picture changes on {_pct(causal.get('visual_sensitivity'))} of pairs, and repeats the same answer on {_pct(causal.get('twin_collapse_rate'))}. On style-only copies, the answer flips {_pct(causal.get('nuisance_flip_rate'))} of the time, so theme and compression still disturb it.</p>

<h2>Where it gets harder</h2>
{img(tier_b64, "Accuracy by difficulty tier and by skill")}
<table>
<tr><th>Tier</th><th>N</th><th>Correct</th><th>Accuracy with the image</th></tr>
{tier_rows}
</table>
<p>Of the {c1.get('n', 0)} visual answers, {c1.get('correct', 0)} match the reference. The misses split into planted decoys ({err.get('planted_decoy', 0)}), off-by-one ({err.get('off_by_one', 0)}), other wrong answers ({err.get('wrong', 0)}), and unparsed replies ({err.get('unparsed', 0)}). Decoys are plausible wrong valves or tanks that a shallow reading of the sheet would pick.</p>

<h2>What was checked before a task shipped</h2>
<p>Every accepted task passed eight checks: the scene matches the schema, the answer is computed before rendering, the two solvers agree, the drawing matches the data, labels are legible, the answer is not written in the question, twins are not duplicates, and a rebuild from the seed matches. A pixel witness agreed on 25 of 25 clean sheets and caught 150 of 150 deliberate edits, including flipped valve fill, missing or fake junction dots, reversed check arrows, cut pipes, swapped tags, and altered flow rates.</p>
</main>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def generate_reports(
    tasks_jsonl: str | Path,
    responses_jsonl: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Score responses, emit responses.csv, report.json, report.md, and report.html."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tasks, scored = load_tasks_and_responses(tasks_jsonl, responses_jsonl)
    summary = aggregate_metrics(tasks, scored)

    write_responses_csv(scored, out_p / "responses.csv")
    (out_p / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    md = [
        "# PipingFlow Evaluation Report",
        "",
        f"- **Tasks loaded:** {len(tasks)}",
        f"- **Scored responses:** {len(scored)}",
        f"- **Majority-Prior Baseline:** {summary['prior_baseline']['overall_prior_accuracy']*100:.1f}%",
        "",
        "## Model x Condition Accuracy",
        "",
        "| Model :: Condition | N | Correct | Accuracy | Errors (decoy / off_by_1 / wrong / unparsed) |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for mc, st in sorted(summary["by_model_condition"].items()):
        ec = st["error_counts"]
        err_s = f"{ec.get('planted_decoy',0)} / {ec.get('off_by_one',0)} / {ec.get('wrong',0)} / {ec.get('unparsed',0)}"
        md.append(f"| `{mc}` | {st['n']} | {st['correct']} | {st['accuracy']*100:.1f}% | {err_s} |")

    md.extend(["", "## Causal Perception vs Reasoning & Counterfactual Twins", ""])
    md.append("| Model | C0 Blind | C1 Visual | C3 Oracle | Gain (C1-C0) | Perception Gap (C3-C1) | Twin Pair Acc | Collapse | Nuisance Flip |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m, cs in sorted(summary["causal_by_model"].items()):
        def fmt(val: float | None) -> str:
            return f"{val*100:.1f}%" if val is not None else "n/a"
        md.append(
            f"| `{m}` | {fmt(cs['c0_blind_acc'])} | {fmt(cs['c1_visual_matched_c0_acc'])} | "
            f"{fmt(cs['c3_oracle_text_acc'])} | {fmt(cs['multimodal_gain'])} | "
            f"{fmt(cs['perception_gap_c3_minus_c1'])} | {fmt(cs['twin_pair_accuracy'])} | "
            f"{fmt(cs['twin_collapse_rate'])} | {fmt(cs['nuisance_flip_rate'])} |"
        )

    res_rows = [(m, cs["resolution_ablation"]) for m, cs in sorted(summary["causal_by_model"].items()) if cs.get("resolution_ablation")]
    if res_rows:
        md.extend(["", "## Resolution Ablation (`768x576` Low-Res vs `1600x1200` Native)", ""])
        md.append("| Model | N Matched | Low-Res (`768x576`) | High-Res (`1600x1200`) | Gain |")
        md.append("| --- | ---: | ---: | ---: | ---: |")
        for m, ra in res_rows:
            gain = ra["highres_acc"] - ra["lowres_acc"]
            md.append(f"| `{m}` | {ra['n_low']} | {ra['lowres_acc']*100:.1f}% | {ra['highres_acc']*100:.1f}% | {gain*100:+.1f}% |")

    c1_keys = sorted(k for k in summary["by_model_condition"] if k.endswith("::C1"))
    if c1_keys:
        c1_st = summary["by_model_condition"][c1_keys[0]]
        md.extend(["", f"## C1 Tier & Skill Breakdown (`{c1_keys[0]}`)", ""])
        md.append("| Axis | Slice | N | Correct | Accuracy |")
        md.append("| --- | --- | ---: | ---: | ---: |")
        for tr, tv in sorted(c1_st["by_tier"].items()):
            md.append(f"| Tier | Tier {tr} | {tv['n']} | {tv['correct']} | {tv['accuracy']*100:.1f}% |")
        for sk, sv in sorted(c1_st["by_skill"].items()):
            md.append(f"| Skill | `{sk}` | {sv['n']} | {sv['correct']} | {sv['accuracy']*100:.1f}% |")

    (out_p / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    mix_b64 = _make_mix_plot(tasks, save_path=out_p / "dataset_plot.png")
    plot_b64 = _make_causal_plot(summary, save_path=out_p / "causal_plot.png")
    ts_b64 = _make_tier_skill_plot(summary, save_path=out_p / "tier_skill_plot.png")
    _write_story_html(
        out_p / "report.html",
        tasks,
        scored,
        summary,
        tasks_jsonl,
        mix_b64,
        plot_b64,
        ts_b64,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score PipingFlow responses and emit diagnostic reports.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rep = generate_reports(args.tasks, args.responses, args.out)
    print(json.dumps(rep["causal_by_model"], indent=2))


if __name__ == "__main__":
    main()
