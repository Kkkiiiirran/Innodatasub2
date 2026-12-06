# PipingFlow Evaluation Report

- **Tasks loaded:** 75
- **Scored responses:** 350
- **Majority-Prior Baseline:** 33.3%

## Model x Condition Accuracy

| Model :: Condition | N | Correct | Accuracy | Errors (decoy / off_by_1 / wrong / unparsed) |
| --- | ---: | ---: | ---: | --- |
| `google:gemini-3.1-flash-lite::C0` | 20 | 0 | 0.0% | 0 / 0 / 0 / 0 |
| `google:gemini-3.1-flash-lite::C1` | 75 | 0 | 0.0% | 0 / 0 / 0 / 0 |
| `google:gemini-3.1-flash-lite::C3` | 60 | 0 | 0.0% | 0 / 0 / 0 / 0 |
| `google:gemini-3.5-flash-lite::C0` | 60 | 14 | 23.3% | 16 / 2 / 28 / 0 |
| `google:gemini-3.5-flash-lite::C1` | 75 | 34 | 45.3% | 12 / 8 / 19 / 0 |
| `google:gemini-3.5-flash-lite::C3` | 60 | 40 | 66.7% | 8 / 1 / 10 / 0 |

## Causal Perception vs Reasoning & Counterfactual Twins

| Model | C0 Blind | C1 Visual | C3 Oracle | Gain (C1-C0) | Perception Gap (C3-C1) | Twin Pair Acc | Collapse | Nuisance Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `google:gemini-3.1-flash-lite` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `google:gemini-3.5-flash-lite` | 23.3% | 45.0% | 66.7% | 21.7% | 21.7% | 26.7% | 20.0% | 66.7% |
