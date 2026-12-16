# Agent Instructions

## Mandatory continuous improvement finish gate

This owner-wide rule applies to every substantive investigation, incident, bug fix, feature, operational task, research task, and review, including agent handoffs and scheduled work.

- **Before work:** read the relevant entries in `MEMORY.md` (correctness and failure lessons) and `EFFICIENCY.md` (verified reusable faster paths). Reuse them only while their assumptions match fresh evidence; read any additional repository-specific instructions. Do not repeat an expensive or failed approach without a documented reason.
- **Finish the original work first:** resolve and verify the requested result at the appropriate evidence level. During the work, capture material friction: repeated checks, manual steps, failed attempts, missing tools, duplicate I/O, CI/runtime bottlenecks, token/call cost, or repeated implementation effort.
- **Then improve the way:** before declaring the task complete, closing its issue, requesting merge, or handing it off, review that friction and choose exactly one outcome:
  1. `Efficiency review: improved` — implement the smallest safe reusable improvement (automation, tool/intent API, batching, shared helper, targeted test, runbook, or equivalent) in the same change when within scope. Verify the faster path and preserved behavior; record **Friction**, **Faster path**, **Evidence**, **Use when**, and **Guardrail** in `EFFICIENCY.md`. Record durable correctness/architecture lessons in `MEMORY.md` in the same change. Quantify actual time/call/CPU/cost savings when measured; label estimates and hypotheses honestly.
  2. `Efficiency review: follow-up required` — when a real improvement needs a separate scope, authorization, or more validation, create or update a linked actionable issue (or report the specific approval blocker if tracking is unavailable). Include observed friction, root cause/evidence, proposed reusable fix, acceptance criteria, expected benefit and verification plan; deduplicate against existing work. Do not claim it has been implemented or measured, and do not let the improvement disappear after the original task closes. Record only proven reusable lessons in `EFFICIENCY.md`.
  3. `Efficiency review: no reusable lesson found` — explicitly report this only after a genuine review finds no worthwhile reusable improvement. Never use this outcome to conceal a known unresolved bottleneck.
- **Enforce at handoff:** include the selected outcome, evidence, and any follow-up link in the PR description, issue handoff, or final report. Owners/reviewers/supervisors must request a missing review before treating substantive work as complete; never create duplicate follow-ups.
- **Guardrails:** efficiency never justifies weakened correctness, safety/security, authorization, data ownership, idempotency, auditability, research integrity, required tests, CI, or release gates. Do not fabricate metrics, cache stale authoritative evidence, skip post-write verification, run unauthorized mutations, or add speculative complexity. Keep secrets, customer data and transient runtime state out of project memory.

The goal is not just to solve a problem once: leave a demonstrably better way to solve it next time, or a tracked route to that improvement.

Before substantive work in this repository, read both `MEMORY.md` and `PolyNet_paper.md`.

Use relevant durable lessons from `MEMORY.md` to shape the research plan, implementation, benchmark design, and interpretation of results. Memory is guidance, not live evidence: verify current code, experiments, artifacts, and measurements fresh.

If current reproducible evidence conflicts with memory, current evidence wins. Update stale memory when the durable lesson has changed. Do not repeat a documented failed approach without new evidence explaining why the situation differs.

When verified work produces a reusable research or engineering lesson, add the generalized lesson to `MEMORY.md` in the same change.

A substantive task is not fully investigated until the relevant project memory has been consulted and applied.

## Research rules

- Keep proposed, implemented, measured, and hypothetical claims explicitly separate.
- Do not present theoretical FLOP reduction as measured end-to-end speedup.
- Every approximate node must be evaluated for both local approximation error and downstream task quality.
- Preserve exact/standard fallbacks when approximation confidence or applicability is insufficient.
- Record enough benchmark metadata to reproduce model revision, task, hardware/software stack, precision, batch/sequence shape, baseline, and measurement procedure.
- Compare against strong relevant baselines rather than only an unoptimized implementation.
- Do not cherry-pick favorable batches or evaluation inputs; separate calibration/training data from evaluation data when overfitting is possible.
- Keep hardware-specific implementation details behind backend/runtime boundaries where practical.
- Treat `titishop-import/` as repository data material, not evidence of a live TitiShop production integration.
- Update tests, experiments, and documentation together when changing the meaning or contract of a PolyNet component.