# PipingFlow Human Visual Audit Sheet

Inspect each generated P&ID image visually against the reference answer and planted decoy.
This audit is strictly observational; never overwrite deterministic reference answers with model guesses.

## `tg_20260_reachable_sinks_t1_A` (Tier 1 | `reachable_sinks` | base)
- **Image:** `tasks/final/images/tg_20260_reachable_sinks_t1_A.png` (crossings=7, valves=7, checks=1)
- **Question:** Trace continuous fluid flow starting from feed header S-1. Fluid passes only through OPEN (hollow white) valves and in the arrow direction of check valves (CK). Intersecting pipes connect ONLY where a solid circular junction dot is drawn; lines crossing without a dot (or via a bridge arc) do not mix. Which downstream tanks receive continuous flow from S-1? List the tank IDs comma-separated in alphabetical order (e.g. FINAL ANSWER: T-8, T-9), or NONE if no tank is reached. End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `T-1, T-2`
- **Planted Decoys:** `['T-1, T-2, T-3']`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20260_reachable_sinks_t1_B` (Tier 1 | `reachable_sinks` | twin)
- **Image:** `tasks/final/images/tg_20260_reachable_sinks_t1_B.png` (crossings=7, valves=7, checks=1)
- **Question:** Trace continuous fluid flow starting from feed header S-1. Fluid passes only through OPEN (hollow white) valves and in the arrow direction of check valves (CK). Intersecting pipes connect ONLY where a solid circular junction dot is drawn; lines crossing without a dot (or via a bridge arc) do not mix. Which downstream tanks receive continuous flow from S-1? List the tank IDs comma-separated in alphabetical order (e.g. FINAL ANSWER: T-8, T-9), or NONE if no tank is reached. End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `T-1, T-2, T-3`
- **Planted Decoys:** `[]`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20391_cross_contamination_t2_A` (Tier 2 | `cross_contamination` | base)
- **Image:** `tasks/final/images/tg_20391_cross_contamination_t2_A.png` (crossings=7, valves=12, checks=4)
- **Question:** Under the valve and check-valve states shown in this P&ID schematic, can chemical feed from S-1 reach tank T-1? Fluid flows only through OPEN (hollow white) valves and in the forward direction of check valves (CK); intersecting pipes connect ONLY at solid circular junction dots. Answer YES or NO (e.g. FINAL ANSWER: YES). End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `YES`
- **Planted Decoys:** `['NO']`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20391_cross_contamination_t2_B` (Tier 2 | `cross_contamination` | twin)
- **Image:** `tasks/final/images/tg_20391_cross_contamination_t2_B.png` (crossings=7, valves=12, checks=4)
- **Question:** Under the valve and check-valve states shown in this P&ID schematic, can chemical feed from S-1 reach tank T-1? Fluid flows only through OPEN (hollow white) valves and in the forward direction of check valves (CK); intersecting pipes connect ONLY at solid circular junction dots. Answer YES or NO (e.g. FINAL ANSWER: YES). End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `NO`
- **Planted Decoys:** `['YES']`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_22171_valve_isolation_min_t3_A` (Tier 3 | `valve_isolation_min` | base)
- **Image:** `tasks/final/images/tg_22171_valve_isolation_min_t3_A.png` (crossings=15, valves=11, checks=4)
- **Question:** What is the minimum set of currently OPEN (hollow white) valves you must close to completely cut off all flow from S-1 to tank T-1? Remember intersecting pipes connect ONLY at solid circular junction dots, and check valves (CK) permit one-way flow only. List the exact valve IDs comma-separated in alphabetical order (e.g. FINAL ANSWER: V-88, V-89). End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `V-08`
- **Planted Decoys:** `[]`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_22171_valve_isolation_min_t3_B` (Tier 3 | `valve_isolation_min` | twin)
- **Image:** `tasks/final/images/tg_22171_valve_isolation_min_t3_B.png` (crossings=15, valves=11, checks=4)
- **Question:** What is the minimum set of currently OPEN (hollow white) valves you must close to completely cut off all flow from S-1 to tank T-1? Remember intersecting pipes connect ONLY at solid circular junction dots, and check valves (CK) permit one-way flow only. List the exact valve IDs comma-separated in alphabetical order (e.g. FINAL ANSWER: V-88, V-89). End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `V-06, V-08`
- **Planted Decoys:** `[]`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20653_fault_impact_flow_t1_A` (Tier 1 | `fault_impact_flow` | base)
- **Image:** `tasks/final/images/tg_20653_fault_impact_flow_t1_A.png` (crossings=10, valves=7, checks=2)
- **Question:** Each active feed header supplies its labeled LPM flow split equally among all downstream tanks it currently reaches (zero LPM if a header reaches no tanks; flows from multiple feed headers into the same tank add together). If valve(s) V-02 fail CLOSED (while all other shown valves, check valves, and dot-junction rules stay unchanged), what total flow in LPM reaches tank T-2? Give only an integer (e.g. FINAL ANSWER: 999). End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `0`
- **Planted Decoys:** `['48']`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20653_fault_impact_flow_t1_B` (Tier 1 | `fault_impact_flow` | twin)
- **Image:** `tasks/final/images/tg_20653_fault_impact_flow_t1_B.png` (crossings=10, valves=7, checks=2)
- **Question:** Each active feed header supplies its labeled LPM flow split equally among all downstream tanks it currently reaches (zero LPM if a header reaches no tanks; flows from multiple feed headers into the same tank add together). If valve(s) V-02 fail CLOSED (while all other shown valves, check valves, and dot-junction rules stay unchanged), what total flow in LPM reaches tank T-2? Give only an integer (e.g. FINAL ANSWER: 999). End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `48`
- **Planted Decoys:** `[]`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20978_single_point_bottleneck_t2_A` (Tier 2 | `single_point_bottleneck` | base)
- **Image:** `tasks/final/images/tg_20978_single_point_bottleneck_t2_A.png` (crossings=12, valves=11, checks=4)
- **Question:** Consider flow from feed header S-1 to tank T-4. Closing which SINGLE currently OPEN valve among [V-01, V-03, V-05, V-06] would completely block all flow from S-1 to T-4? Check bypass loops and remember lines crossing without a junction dot do not connect. Give the single valve ID (e.g. FINAL ANSWER: V-84), or NONE if no single valve in that list isolates the tank. End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `NONE`
- **Planted Decoys:** `['V-01', 'V-03', 'V-05', 'V-06']`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20978_single_point_bottleneck_t2_B` (Tier 2 | `single_point_bottleneck` | twin)
- **Image:** `tasks/final/images/tg_20978_single_point_bottleneck_t2_B.png` (crossings=12, valves=11, checks=4)
- **Question:** Consider flow from feed header S-1 to tank T-4. Closing which SINGLE currently OPEN valve among [V-01, V-03, V-05, V-06] would completely block all flow from S-1 to T-4? Check bypass loops and remember lines crossing without a junction dot do not connect. Give the single valve ID (e.g. FINAL ANSWER: V-84), or NONE if no single valve in that list isolates the tank. End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `V-03`
- **Planted Decoys:** `['V-01', 'V-05', 'V-06']`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer

## `tg_20915_reachable_sinks_t3_A` (Tier 3 | `reachable_sinks` | base)
- **Image:** `tasks/final/images/tg_20915_reachable_sinks_t3_A.png` (crossings=14, valves=13, checks=3)
- **Question:** Trace continuous fluid flow starting from feed header S-2. Fluid passes only through OPEN (hollow white) valves and in the arrow direction of check valves (CK). Intersecting pipes connect ONLY where a solid circular junction dot is drawn; lines crossing without a dot (or via a bridge arc) do not mix. Which downstream tanks receive continuous flow from S-2? List the tank IDs comma-separated in alphabetical order (e.g. FINAL ANSWER: T-8, T-9), or NONE if no tank is reached. End your response with one final line exactly in the form: FINAL ANSWER: <value>
- **Gold Reference Answer:** `NONE`
- **Planted Decoys:** `['T-1, T-2, T-3, T-4']`
- **Advisory Flags:** `['none']`
- [ ] Visually confirmed legible with unique answer
