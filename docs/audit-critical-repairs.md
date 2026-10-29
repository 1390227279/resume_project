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
| T2 Bounded drain and quarantine | Pending | Must cover stuck, completed, transient error and recovery without loading models. |
| T3 Evidence-preserving extraction | Pending | Must cover empty direct JSON, empty Base recovery and successful raw-only scoring. |

## Gates

Backend: `python -m pytest tests -q -p no:cacheprovider` in the resume_backend environment. Baseline: 196 tests plus 2 subtests. No existing assertions may be weakened or removed. Fresh independent review and isolated fault injection follow the final task.

Remaining full-audit findings are tracked in the local user-facing review dated 2026-10-29. Completion of this priority group does not mean that all audit findings are fixed.
