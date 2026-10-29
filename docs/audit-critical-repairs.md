# Critical audit repairs

Baseline: ce4fa20. Scope: C1 session persistence ordering, C2 bounded inference draining, M1 empty extraction evidence. No model, ranking, training or public API redesign.

## Acceptance criteria

1. When an upload writer waits behind another writer, it shall snapshot the current sessions only after acquiring the persistence lock; a newer durable reset intent shall remain true after the waiting writer commits.
2. When inference cancellation does not complete before the drain deadline, the gateway shall fail the request and quarantine subsequent model calls rather than wait forever or overlap inference. OCR workspaces shall remain intact until completion is confirmed; recovery shall release retained workspaces before model use resumes.
3. When an extraction contains no nonblank facts, it shall not replace visible raw text. Failed Base extraction shall retain raw-text scoring and its source marker. An intentionally absent detail object in a successful raw-scoring response remains compatible.

## Execution and evidence

| Task | Status | Evidence |
|---|---|---|
| T1 Snapshot ordering | Complete | tests/test_session_snapshot_concurrency.py:42–51 checks the durable reset flag, generation and owners after a forced competing-writer interleaving; session/reset subset: 19 passed. |
| T2 Bounded drain and quarantine | Complete | tests/test_inference_timeout_safety.py covers deadline return, both-model fencing, unreachable cancellation, retained image bytes and confirmed cleanup/recovery; full backend gate: 203 passed plus 2 subtests. |
| T3 Evidence-preserving extraction | Complete | tests/test_extraction_evidence.py checks empty/whitespace rejection, minimal true evidence, original raw text retained in the scoring prompt, raw-only response compatibility, and all three OCR attempts; targeted subset: 23 passed. |

## Gates

Backend: `python -m pytest tests -q -p no:cacheprovider` in the resume_backend environment. Baseline: 196 tests plus 2 subtests. No existing assertions may be weakened or removed. Fresh independent review and isolated fault injection follow the final task.

Remaining full-audit findings are tracked in the local user-facing review dated 2026-10-29. Completion of this priority group does not mean that all audit findings are fixed.

## Model timeout operation

HTTP inference timeout requests cancellation for at most 30 additional seconds. If completion cannot be established, both model clients are fenced because they share one GPU. Candidate processing fails explicitly instead of waiting forever or overlapping a second model call. A subsequent model request probes the old cancel endpoint; only an explicit `done: true` lifts the fence and removes retained OCR input directories. Network failure alone does not authorize cleanup.

This fence is held by the running gateway. Do not restart just the gateway to bypass it while model workers still run; inspect/restart the project workers together if cancellation cannot recover. Retained temporary inputs must not be manually deleted until the corresponding worker exits. No automatic process killing or model restart is introduced.

## Extraction evidence policy

A normalized extraction must contain at least one nonblank string in the known resume fields. Empty arrays, empty objects, whitespace and default-filled structure do not count. This is a minimal evidence check, not a claim that a single contact field makes the whole resume complete. Empty V3 attempts continue through the existing short retry and raw OCR chain. Empty Base extraction leaves the original raw text intact for scoring. A successful raw-only evaluation may still carry an empty details placeholder, explicitly marked `extraction_source=raw_text`.

The legacy Ollama normalization helper retains its structural-only default for compatibility with its existing tests. The production HTTP OCR client explicitly requires facts; the production V3 router and Base recovery independently apply the same check. Existing tests were not weakened or removed.

## Final priority-group verification (2026-10-29)

Range: ce4fa20..7f9154a. Independent review: PASS for the three scoped acceptance criteria. Full backend gate: 223 tests and 2 subtests passed; baseline 196 and 2 subtests. Nine isolated behavior mutations were killed, none survived. The review caught malformed empty JSON being serialized as raw evidence; the final repair rejects that edge while preserving explicit visible raw text and the legacy helper default. Read/transport failures after request acceptance also use bounded cancellation and quarantine.

Production deployment, actual GPU inference and the remaining full-audit findings are not covered by this priority-group PASS. No service was restarted. The older DEVELOPMENT.md describes a superseded architecture; its deployment and force-stop examples are not current operating instructions.
