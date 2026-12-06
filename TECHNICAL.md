# PipingFlow Technical Architecture & Empirical Findings

## 1. Real-World Application & Visual Stakes

Industrial Piping & Instrumentation Diagrams (P&IDs) govern valve lock-out/tag-out, emergency isolation, and cross-contamination prevention across chemical, petrochemical, and water-treatment facilities (ISA-5.1 / ISO 10628). Unlike clean flowcharts, P&IDs encode safety-critical state in compact local visual primitives:
- **Bowtie valves:** hollow (`OPEN`) vs solid-filled (`CLOSED`).
- **Directional check valves:** filled directional triangles blocking reverse backflow.
- **Pipe cross-overs vs junctions:** solid solder dot = connected T-junction; crossing without dot (or small bridge arc in Tier 1) = electrically/hydraulically isolated cross-over.

Prior Track 2 benchmarks demonstrated that frontier VLMs score near ceiling on generic charts and clean subway routes (`88%–100%`), whereas literature on engineering P&ID parsing reports severe edge-tracing collapse (`~0.03` connectivity F1) when pipes cross densely. `PipingFlow` turns this exact failure mode into a deterministic, pixel-verified benchmark.

## 2. Two-Family Pilot Gate & Winner Selection (`PipingFlow` vs `WarehouseRoute`)

Both candidate packages cleared **Gate 1** (`100%` pixel-witness agreement, `100%` mutation detection `150/150`, `16/16` pytest, exact deterministic rebuild, `0`-drift audit, and Docker container verification). Under **Gate 2** on `n=25` pilot tasks evaluated with identical `google:gemini-3.5-flash-lite` settings:

| Gate 2 Criterion | `PipingFlow` (Winner) | `WarehouseRoute` (Candidate A) |
| --- | --- | --- |
| `C0` Blind Baseline | `20.0%` (`4/20`) | `35.0%` (`7/20`, binary guessing) |
| `C1` Visual Accuracy | `36.0%` (`9/25`) / `40.0%` matched | `32.0%` (`8/25`) / `25.0%` matched |
| `C3` Oracle-Perception Text | `70.0%` (`14/20`, Tier 2 = `100%`) | `45.0%` (`9/20`) |
| Multimodal Gain (`C1 - C0`) | **`+20.0pp`** | `-10.0pp` |
| Visual Perception Gap (`C3 - C1`) | **`+30.0pp`** | `+20.0pp` |
| Monotonic Tier Slope (`C1`) | `60.0% -> 28.6% -> 12.5%` (`-47.5pp`) | `40.0% -> 28.6% -> 25.0%` (`-15.0pp`) |
| Twin Pair Acc / Visual Sens. | `10.0%` / `80.0%` | `0.0%` / `40.0%` |

`PipingFlow` exhibited a cleaner multimodal gain, stronger perception-vs-reasoning separation (`+30.0pp`), steeper monotonic difficulty scaling, higher counterfactual visual sensitivity (`80.0%`), and zero unparsed responses, winning selection for full `tasks/final/` generation (`seed=20260`, `n=75`) and export.

## 3. Dual Solvers & Zero-JSON Pixel-Only Witness

- **Data-first pipeline (`factory/runner.py`):** Every scene is serialized canonically (`data/<task_id>.json`, SHA-256 hashed) **before** rendering `clean/<task_id>.png` (`1600x1200`, `Agg`, `metadata={"Software": None}`).
- **Two independent logical solvers (`gen/solver.py`):**
  - `solve_primary`: Directed NetworkX graph traversal with valve/check-valve gating and decoy synthesis (e.g., naive undirected/open-all/cross-leak routes).
  - `solve_independent`: Alternate edge-incidence matrix relaxation over canonical JSON.
- **Zero-JSON pixel-only witness (`validate/witness.py`):** Reads **only the PNG pixel matrix**:
  1. Strips optional `48 px` white border padding.
  2. Locates source boxes (`S-*`) on the left margin and tank boxes (`T-*`) on the right margin by border color and decodes tags + `LPM` rates via zero-mean normalized cross-correlation (NCC) against `DejaVu Sans Mono` glyph templates.
  3. Detects symbol bounding boxes (`V-*`, `CK-*`), classifies valve fill ratio (`OPEN` vs `CLOSED`), infers check-valve orientation from triangle ink centroid asymmetry relative to pipe orientation, and traces horizontal/vertical dark pipe pixel runs.
  4. Distinguishes T-junction solder dots (`>55%` ink in outer annulus quadrants) from plain non-dot crossings and jump arcs, builds an independent NetworkX `DiGraph` from pixels alone, and re-solves every task.
- **8-Check Gauntlet (`validate/checks.py`) & 7-Mutator Self-Test (`validate/selftest.py`):** `25/25` clean witness agreement (`100%`) and **`150/150` (`100.0%`)** mutations caught (`flip_valve_fill`, `erase_junction_dot`, `add_fake_junction_dot`, `flip_check_arrow`, `cut_pipe`, `swap_tags`, `corrupt_flow_lpm`).

## 4. Full Frozen Benchmark Results (`tasks/final/`, `n=75`)

### A. Causal Attribution & Tier Scaling (`google:gemini-3.5-flash-lite`, `195/195` OK)
- **Overall:** `C0` Blind = **`23.3%`** (`14/60`, below the **`33.3%`** majority-prior baseline), `C1` Visual = **`45.3%`** (`34/75`, **`45.0%`** matched `27/60`), `C3` Oracle-Perception Text = **`66.7%`** (`40/60`).
- **Perception vs. Reasoning Split:**
  - `reachable_sinks`: `C0 21.4% -> C1 41.2% -> C3 78.6%` (`+37.4pp` perception gap).
  - `valve_isolation_min`: `C0 0.0% -> C1 23.1% -> C3 60.0%` (`+36.9pp` perception gap).
  - `single_point_bottleneck`: `C0 25.0% -> C1 37.5% -> C3 50.0%` (`+12.5pp` perception gap).
  - `fault_impact_flow`: `C0 25.0% -> C1 35.7% -> C3 41.7%` (`+6.0pp` perception gap — chaining subtraction/fractions remains hard even in text).
  - `cross_contamination`: `C0 41.7% -> C1 86.7% -> C3 100.0%`.
- **Tier Slope (`C1` vs `C3`):** `C1` drops monotonically from Tier 1 (`59.3%`) -> Tier 2 (`40.0%`) -> Tier 3 (`34.8%`), while `C3` recovers to **`72.2%`** at Tier 3 (`-37.4pp` visual degradation caused directly by dense crossings).

### B. Error Taxonomy & Concrete Failure Exemplars
- Across `75` `C1` responses: `34` `correct`, **`12` `planted_decoy`**, `8` `off_by_one`, `2` `near_miss`, `19` `wrong`, **`0` `unparsed`**.
- **Planted Decoy + `C1`/`C3` Exemplar (`tg_22482_single_point_bottleneck_t3_A`, Tier 3):** Gold = `V-01`; `C1` picked planted bypass decoy `V-10`, whereas `C3` solved `V-01` cleanly.
- **Counterfactual Twin Collapse Exemplar (`tg_23666_cross_contamination_t3_A/B`, Tier 3):** Flipping `V-03` from solid `CLOSED` (`A`, Gold = `NO`) to hollow `OPEN` (`B`, Gold = `YES`) caused `gemini-3.5-flash-lite` to collapse to `YES/YES` visually (`C1`), despite answering `NO` cleanly under `C3` text.

### C. Pilot Cross-Model & Environment Notes
- On the 25-task pilot (`tasks/pilot/`), `openrouter:nvidia/nemotron-3.5-super-vl:free` completed `20/20` `C0` (`35.0%`) and `17/25` `C1` (`24.0%` overall, `0.0%` twin pair accuracy, `50.0%` collapse) before hitting OpenRouter's 50 RPD free account quota (`429`). During the secondary `gemini-3.1-flash-lite` sweep on `tasks/final/`, the Google AI Studio free project quota returned `403 PERMISSION_DENIED` after 3 calls; those interrupted error rows were cleanly excluded before generating the final `195`-row report verified by `validate.audit`. Open-weight GPU (`Qwen3-VL-4B`, `InternVL3.5-4B`, `Gemma-4-E4B` with `max_pixels` ablation) and `kaggle_benchmarks` scripts are included in `notebooks/` for Kaggle execution.
