# PipingFlow Evaluation Report

- **Tasks loaded:** 75
- **Scored responses:** 195
- **Majority-Prior Baseline:** 33.3%

## Model x Condition Accuracy

| Model :: Condition | N | Correct | Accuracy | Errors (decoy / off_by_1 / wrong / unparsed) |
| --- | ---: | ---: | ---: | --- |
| `google:gemini-3.5-flash-lite::C0` | 60 | 14 | 23.3% | 16 / 2 / 28 / 0 |
| `google:gemini-3.5-flash-lite::C1` | 75 | 34 | 45.3% | 12 / 8 / 19 / 0 |
| `google:gemini-3.5-flash-lite::C3` | 60 | 40 | 66.7% | 8 / 1 / 10 / 0 |

## Causal Perception vs Reasoning & Counterfactual Twins

| Model | C0 Blind | C1 Visual | C3 Oracle | Gain (C1-C0) | Perception Gap (C3-C1) | Twin Pair Acc | Collapse | Nuisance Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `google:gemini-3.5-flash-lite` | 23.3% | 45.0% | 66.7% | 21.7% | 21.7% | 26.7% | 20.0% | 66.7% |

## C1 Tier & Skill Breakdown (`google:gemini-3.5-flash-lite::C1`)

| Axis | Slice | N | Correct | Accuracy |
| --- | --- | ---: | ---: | ---: |
| Tier | Tier 1 | 27 | 16 | 59.3% |
| Tier | Tier 2 | 25 | 10 | 40.0% |
| Tier | Tier 3 | 23 | 8 | 34.8% |
| Skill | `cross_contamination` | 15 | 13 | 86.7% |
| Skill | `fault_impact_flow` | 14 | 5 | 35.7% |
| Skill | `reachable_sinks` | 17 | 7 | 41.2% |
| Skill | `single_point_bottleneck` | 16 | 6 | 37.5% |
| Skill | `valve_isolation_min` | 13 | 3 | 23.1% |
