# PRODUCT_DATASHEET: PipingFlow Visual Task & RL/SFT Pack

## 1. Motivation & Provenance
- **Dataset Name:** `PipingFlow` Frozen Benchmark & RL/SFT Pack (`seed=20260`, ISA-5.1 / ISO 10628 P&ID Routing)
- **Total Validated Tasks:** `75` (`30` base, `30` counterfactual twins, `5` `nuisance_theme`, `5` `nuisance_jpeg`, `5` `nuisance_border`)
- **Skill Distribution:** `reachable_sinks` (`17`), `single_point_bottleneck` (`16`), `cross_contamination` (`15`), `fault_impact_flow` (`14`), `valve_isolation_min` (`13`).
- **Tier Distribution:** Tier 1 (`27`), Tier 2 (`25`), Tier 3 (`23`).
- **Frozen Dataset Checksum (`tasks/final/manifest.json`):** `tasks_jsonl_sha256 = 622606f3a44ba944d674ecab323f61938a5fb51973bfa74e47f8f67e39da206f` (`accepted_groups: 30`, `gen_error: 1`).

## 2. RL & SFT Product Pack (`product/sample_pack/MANIFEST.json`)
- **`envs.jsonl` (`75` RL environments):** Contains `prompt`, `image`, `image_sha256`, `data_sha256`, `checks_passed`, and `reward_spec` (`answer_type`, `ref_answer`, `decoy_answers`). `sha256:74593c63c41cf3432b3f9d5fdbed9d4b7008bf63336950e5a720d628836cd6e4`
- **`sft.jsonl` (`75` process-supervised worked solutions):** Deterministic step-by-step traces verified to score `1.0` against `verifier.py`. `sha256:4812dc8708e9acb699000313248fe1bf000c6d5687b6d634568415ee12b81f3b`
- **`verifier.py` (standalone zero-dependency verifier):** Enforces strict `FINAL ANSWER:` extraction, hedge rejection (`0.0`), and trap-aware shaping (`0.5` only for off-by-one/near-miss, pinning all `decoy_answers` strictly at `0.0`). `sha256:00a17174b1e2fb67aa15b7700f387ddebec17d2af8377df03f43fb5d2592fa34`
- **Innodata Redlite Bundle (`product/redlite/`):** Exported `dataset.jsonl` + `runs.jsonl` via `eval/redlite_adapter.py`.

## 3. Validation, Repeatability & Audit Evidence
- **Unit & End-to-End Tests (`evidence/pytest.txt`):** `16/16 PASSED` (and `16 passed` inside Linux Docker `piping-flow-verify`).
- **Pixel-Only Witness & Mutation Self-Test (`evidence/selftest.json`):** `25/25` (`100.0%`) clean witness agreement; `150/150` (`100.0%`) mutations caught across all 7 corruption types (`0` missed).
- **Deterministic Rebuild (`evidence/rebuild_diff.txt` & `evidence/docker_verify.txt`):** `20/20` rebuilt tasks match `0` data SHA diffs and `0` PNG SHA diffs on both Windows and Linux Docker (`fonts-dejavu-core`).
- **Automated Claims Audit (`evidence/audit.txt`):** `AUDIT PASSED: True`, `0` SHA mismatches, `0` metric drift across all `195` scored evaluation rows.

## 4. Documented Scope, Priors & Limitations
- **Majority-Class Priors (`tasks/final/`):** Overall `33.3%` (`valve_isolation_min` `20.0%`, `reachable_sinks` `21.4%`, `fault_impact_flow` `25.0%`, `cross_contamination` `50.0%`, `single_point_bottleneck` `50.0%`).
- **Known Scope Limits:** Witness verifies topology, junction dots, valve fill states, check-valve orientations, and `DejaVu Sans Mono` tags directly from pixels; under arbitrary external fonts or heavily distorted non-synthetic scans, tag OCR requires fine-tuned OCR fallback.
- **Intended Use:** VLM diagnostic evaluation (`C0/C1/C3` + counterfactual pairs) and verifiable RL/SFT training on process flow isolation; not certified for live plant safety interlocks without licensed P.E. review.
