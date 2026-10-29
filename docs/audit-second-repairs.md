# Second audit repair group

Baseline: bc518f1. Date: 2026-10-29. Scope: M2–M5 only. Preserve the existing models, prompts, six scores, Top25 and final display policy. No model/service starts, real-document migration or cleanup is part of this delivery.

## Acceptance criteria

1. M2: When JD text exceeds 4096 UTF-8 bytes after trimming, submission and direct Qwen input shall reject it rather than truncate it. For accepted long JD, Stage1 shall encode all tokenizer windows and pool their normalized embeddings into one normalized query; short JD shall retain its original encoding. A combined scoring input above 8192 tokens shall fail explicitly as nonretryable MODEL_INPUT_TOO_LONG, without retrying the same overlong input on Base.
2. M3: When a deletion waits for the S1 lock, it shall recheck session ownership/lifecycle, pool generation, and queued/running work after acquiring the lock. A task/upload accepted during that wait shall cause 409 DATABASE_BUSY, with no file, vector or metadata removed. A reset or expired session shall not authorize a stale deletion.
3. M4: Before a new managed raw document leaves upload staging, its session ownership and source metadata shall be saved durably. A crash immediately after the move shall leave a recoverable owner; a persistence failure before the move shall leave no new raw file. Tests shall exercise temporary samples only; existing unowned raw files shall not be scanned or deleted automatically.
4. M5: New FAISS saves shall commit vectors and ID mapping in one atomic snapshot, while loaders retain compatibility with legacy version-1 index+metadata pairs. A failed new commit shall leave the old snapshot loadable. Corrupt persisted indexes shall block startup instead of silently replacing recall with an empty index. No destructive automatic migration or rebuild of current data.

## Execution plan

| Task | Files | Gate | Status |
|---|---|---|---|
| T1 JD contract | input_limits.py, schemas.py, vectorizer.py, decision_agent.py, ocr_client.py, candidate_processing.py, main.py capabilities, new JD regressions | Full backend suite | Complete: 230 passed + 2 subtests; test_jd_input_contract.py checks byte boundaries, full-tail pooling and nonretryable typed errors. |
| T2 Delete locking | main.py deletion, new deletion interleaving tests | Full backend suite | Complete: 239 passed + 2 subtests; test_delete_interleaving.py covers queued/running tasks/uploads, expiry/reset/generation changes and unrelated sessions. |
| T3 Durable upload admission | upload_v2.py, main.py upload-failure cleanup, new interrupted-admission tests | Full backend suite | Complete: 242 passed + 2 subtests; test_upload_durable_admission.py checks ownership on move, rejected persistence, unlink failure and later session cleanup. |
| T4 Atomic index recovery | faiss_engine.py, main.py startup/rollback discovery, new persistence/recovery tests | Full backend suite | Complete: metadata-only and legacy loading, pre/post-commit interruptions, valid startup and corrupt-startup refusal pass; full gate 251 passed + 2 subtests. |

Backend gate: `/root/miniconda3/envs/resume_backend/bin/python -m pytest tests -q -p no:cacheprovider`. Baseline 223 tests plus 2 subtests. Existing assertions must not be weakened, skipped or deleted. Each task is committed after its gate; independent review and isolated fault injection follow the final task.

## Design boundaries

The JD byte limit is an explicit conservative admission budget, not a guarantee that every JD+OCR resume fits the scoring budget. Combined-input checks remain exact, with no hidden truncation. Query window pooling changes only long-JD representation; it does not prove improved ranking metrics and is not a new benchmark result.

Long query windows are slices of the exact original characters, with their token counts checked against the encoder payload budget. They are not decoded WordPiece windows: decoding a window starting with a continuation token can add `##` artifacts and incorrectly exceed the budget. Concatenating the windows preserves every original character, including the final requirements.

Version-2 FAISS metadata will carry the serialized vectors and ID map together. The legacy binary remains untouched for compatibility/rollback; runtime discovery must recognize metadata-only snapshots. This avoids adding generation directories or per-file hash checks.

## Format and operation

The committed version-2 snapshot is `<index_path>.meta.json`, containing base64-serialized FAISS bytes, dimension and anonymous IDs in one atomic file replacement. New empty installations need no standalone `<index_path>` binary. Only `FAISSEngine.load_index` should read snapshots; direct `faiss.read_index(index_path)` is the legacy binary interface and will not read the new format. No current runtime consumer uses that direct interface.

Existing version-1 pairs remain readable. Saving a recovered legacy index produces a version-2 snapshot without touching its old binary. Existing documents and snapshots have not been migrated or deleted during this repair. A corrupt/missing member in a persisted legacy pair or a corrupt version-2 snapshot stops gateway startup with an explicit recovery error; it does not silently rebuild an empty pool.

## Final independent verification

Range bc518f1..5fb6091: PASS, four acceptance criteria covered by exact test assertions. Full backend gate independently passed 252 tests plus 2 subtests (baseline 223 plus 2). Final isolated behavior sensor killed 11 of 11 mutations with no surviving fault. The earlier WordPiece round-trip gap was fixed and reverified using original character slices. No existing tests were deleted, skipped or weakened. No service restart, model-weight loading, real-user data operation or live migration took place. Source changes require a later safe service restart to become active.
