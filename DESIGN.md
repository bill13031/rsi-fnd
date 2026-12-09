# RSI-FND design (confirmed 2026-12-04)

Goal: maximize independently measured FakeTT and FakeSV test accuracy (target >=90% each); no achieved accuracy claim. Content credibility assessment, not exclusively claim verification. Keep official test labels and examples out of evolution.

## Decisions
- Dynamic JSON harness, unified parameterized operations (including composite workflows), hybrid execution, persistent cache keyed only by dataset, sample ID and operation ID.
- Adaptive short plans, full state plus policy view, bounded operation and inference budgets, policy termination with enforced limits.
- Intervention evaluation, forced/autonomous evaluation, semantic and behavioral deduplication, constrained accuracy objective, fixed evaluation budget, separated data permissions with dynamic hard-case sampling.
- Single strong base workflow; hypothesis-driven and solution-first discovery; bounded high-budget exploration; learnable rather than raw oracle coverage.
- Archive-guided LLM search: create/modify/compose/simplify; sparse evaluation (unknown != wrong), dual capability/deployment acceptance, adaptive switching.
- Hybrid intermediate/predictive workflows, information routing, evolving judgement principles, unified decision policy; reasoning and judgement evolution; parameter training optional.
- Structured self-editing optimizer; fixed external evaluator; broad strategy mutation; equal-budget short-horizon meta-evaluation; periodic/bottleneck trigger; actual accuracy gain primary.
- Raw LVLM first; compare supervised baseline later; train only when bottleneck warrants it, checkpoint-based SFT/LoRA and replay, optional consolidation.
- Judge-first development, minimal Python, benchmark both datasets first, RSI after self-evolving baseline, existing branch.

## Roadmap
0. Base reasoning and independent judge, cache, direct control, data validation.
1. Judge-only evolution on frozen reasoning: discovery/contrast, independent screening, repair/regression, global dev selection.
2. Reasoning evolution with fixed judge and archive.
3. Dynamic information routing and unified decision.
4. Joint self-evolution with fixed history-aware optimizer.
5. Recursive optimizer self-editing with matched budgets and starting states.
6. Optional post-training.
7. Frozen official test and ablations.

## Evaluation
Separate discovery, screening, dev and meta-selection data. Keep official test untouched until freeze. Compare candidates on paired samples; report accuracy, macro-F1, per-class metrics, repairs, regressions, logical/actual compute. Compare RSI with history-aware fixed optimizer under matched total budgets including meta-search. Model updates do not invalidate caches automatically; use explicit refresh or a distinct operation ID for controlled comparisons. Avoid treating oracle coverage as achievable accuracy.

## 2026-12-04 revision
FakeSV is the first benchmark. Cache identity is (dataset, video_id, operation_id); model, inputs, and generation settings are provenance only. Explicit overwrite refreshes selected IDs. A newly evolved judge is a distinct operation; do not silently change an existing ID's meaning. Refreshing reasoning does not automatically refresh dependent judges: explicitly refresh them too, or use a separate cache database for controlled experiments.

## 2026-12-07 — Revised knowledge-centric architecture
Expert 1 (Analyst) owns analysis knowledge, initially frozen and eventually supplied from Factor-FND. Expert 2 owns feedback and prediction knowledge; it can request named aspects or predict using accumulated analysis. Workflows arise from bounded interactions, not a required classifier archive. Evolve Expert 2 first: prediction-only, feedback-only, joint. Local knowledge edits preserve unrelated entries; fixed external paired evaluation controls acceptance. Shared development pool with per-round disjoint discovery/screening and whole-pool selection; independent validation/test stay separate. Expert 3 later diagnoses failures across analysis/feedback/prediction and learns from failed modification attempts using persistent optimization experience. Memory-based recursive improvement is a research hypothesis, not established by retries alone; compare cross-problem optimization gains under equal budgets. No required parameter training or separate meta-agent.

## 2026-12-07 — Current implementation scope supersedes previous roadmap
Use 65 high-importance Factor-FND factors supplied in CSV as frozen Expert 1 analysis interfaces. Cache per-sample natural-language factor reasoning under stable factor IDs. Before Expert 2 knowledge evolution, run a controlled pilot on a shared representative development panel: top-k, uniform/importance-weighted random global combinations, variable information budget, reasoning-only and prediction revision (optional augmented raw media). Compare against the exact DIRECT prompt and repeat controls. Knowledge representation, sample-specific exploration and knowledge abstraction remain undecided. Do not implement self-evolution until these decisions are discussed. Remove prior premature implementations from active package; retain Git history.
