# PipingFlow — Industrial P&ID Valve & Cross-Over Process Routing Benchmark

**Track 2 Winning Candidate** (Selected empirically over `WarehouseRoute` under Gate 1 + Gate 2 pilot selection).

`PipingFlow` is a standalone, seeded Visual Task Factory for chemical and water-treatment Piping & Instrumentation Diagrams (ISA-5.1 / ISO 10628). It isolates visual topology perception failures — distinguishing hollow (OPEN) vs solid (CLOSED) bowtie valves, directional check-valve arrows, and solid T-junction dots vs non-connecting pipe cross-overs — from multi-hop graph reasoning via matched `C0 / C1 / C3` causal ablation, counterfactual twins, and a true **zero-JSON pixel-only witness**.

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
python -m validate.selftest --count 25 --out evidence/selftest.json
python -m factory.cli generate --seed 20260 --count 30 --tiers 1,2,3 --include-twins --include-nuisance --repro-sample 10 --out tasks/final
python -m factory.cli rebuild-check --seed 101 --count 10
python -m factory.export --tasks tasks/final/tasks.jsonl --out product/sample_pack
python -m eval.report --tasks tasks/final/tasks.jsonl --responses results/final/responses.jsonl --out results/final
python -m eval.redlite_adapter --tasks tasks/final/tasks.jsonl --responses results/final/responses.jsonl --out product/redlite
python -m validate.audit --root . --out evidence/audit.txt
```

## Five Orthogonal P&ID Visual Skills

1. `reachable_sinks` — Trace active downstream flow from source header `S-k` through open valves, forward check valves, and T-junctions across non-connecting cross-overs (`set`).
2. `cross_contamination` — Determine whether fluid from chemical header `S-a` can reach protected vessel `T-b` (`YES/NO` with balanced priors).
3. `valve_isolation_min` — Find the unique minimal set of OPEN valves to shut to isolate target tank `T-b` from source `S-a` without starving parallel protected vessel `T-p` (`set`).
4. `fault_impact_flow` — After closing tripped valve(s), compute total remaining nominal flow (`LPM`) reaching target vessel `T-b` under equal-split feed distribution (`integer`).
5. `single_point_bottleneck` — Identify the single OPEN candidate valve whose closure cuts off downstream flow from `S-a` to `T-b`, or `NONE` if parallel bypasses sustain flow (`mcq`).

## Headline Verified Findings (`tasks/final/`, `n=75`, `seed=20260`)

- **Validation & Determinism:**
  - `pytest`: **`16/16 PASSED`** (re-verified locally and inside Linux Docker container `piping-flow-verify`).
  - **Pixel-Only Mutation Self-Test (`evidence/selftest.json`):** `25/25` (`100.0%`) clean witness agreement; **`150/150` (`100.0%`)** mutations caught across `flip_valve_fill`, `erase_junction_dot`, `add_fake_junction_dot`, `flip_check_arrow`, `cut_pipe`, `swap_tags`, and `corrupt_flow_lpm` (`0` missed).
  - **Deterministic Rebuild (`evidence/rebuild_diff.txt`):** `20/20` tasks checked, `0` data SHA diffs, `0` image SHA diffs (`exact_byte_reproducible: true`).
  - **Zero-Drift Claims Audit (`evidence/audit.txt`):** `AUDIT PASSED: True` (`FAILURES: []`, `0` hash mismatches).
- **Live Evaluation (`google:gemini-3.5-flash-lite`, `195/195` OK calls, `0` unparsed):**
  - **Majority-Prior Baseline:** `33.3%` | **`C0` Blind (Text-Only):** `23.3%` (`14/60`, `16` planted decoys hit) | **`C1` Visual:** **`45.3%`** overall (`34/75`), **`45.0%`** matched (`27/60`) | **`C3` Oracle-Perception Text:** **`66.7%`** (`40/60`).
  - **Causal Decomposition:** **`+21.7pp` true multimodal gain (`C1 - C0`)** and **`+21.7pp` pure visual perception gap (`C3 - C1`)** — proving graph reasoning succeeds (`78.6%` on `reachable_sinks`, `100.0%` on `cross_contamination` in `C3`) while visual perception degrades sharply with crossing density.
  - **Monotonic Tier Difficulty (`C1`):** Tier 1 **`59.3%`** (`16/27`) -> Tier 2 **`40.0%`** (`10/25`) -> Tier 3 **`34.8%`** (`8/23`), whereas `C3` stays at **`72.2%`** on Tier 3 (`-37.4pp` perception gap at Tier 3 density).
  - **Counterfactual Twins (`30` pairs):** **`26.7%`** Twin Pair Accuracy, `20.0%` collapse rate, `80.0%` visual sensitivity; **Nuisance Flip Rate (`15` pairs):** **`66.7%`**.

## Package Structure

- `gen/`: ISA-5.1 scene schema, deterministic layout & twin sampler (`layout.py`), NetworkX primary + incidence-matrix independent solvers (`solver.py`), deterministic `Agg` P&ID renderer (`renderer.py`).
- `validate/`: Zero-JSON pixel-only topology/valve/OCR witness (`witness.py`), 8-check gauntlet (`checks.py`), 7-mutator self-test (`selftest.py`), advisory visual audit sheet (`review.py`), zero-drift disk audit (`audit.py`).
- `eval/`: Strict parser & taxonomy (`scoring.py`), causal/prior aggregator (`baselines.py`), label-free metamorphic invariance (`invariance.py`), HTML/MD plotter (`report.py`), `redlite` adapter (`redlite_adapter.py`), API runner (`api_eval.py`).
- `factory/` & `export/`: Seeded dataset runner (`runner.py`), CLI (`cli.py`), RL/SFT vendor pack exporter (`export/exporter.py` + `factory/export.py`).
- `notebooks/`: Kaggle T4 GPU open-weight evaluator (`kaggle_open_models.py` for `Qwen3-VL-4B`, `InternVL3.5-4B`, `Gemma-4-E4B` + `max_pixels` sweep) and Kaggle Benchmarks frontier runner (`kaggle_frontier_benchmark.py`).
- `product/`: `sample_pack/` (`75` RL `envs.jsonl`, standalone `verifier.py`, `75` verified CoT `sft.jsonl`, `MANIFEST.json`) and `redlite/` bundle.
