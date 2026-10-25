"""Reset the current pool without restarting models or touching another session."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import httpx
from fastapi import BackgroundTasks, HTTPException

from test_gateway_contract import gateway, make_request, response_body, TEST_SESSION_ID
from test_upload_v2 import isolated, anyio_backend, submit, upload, image

REAL_PERSIST_RUNTIME_STATE = gateway.persist_runtime_state


@pytest.fixture(autouse=True)
def reset_locks(isolated, monkeypatch):
    monkeypatch.setattr(gateway, "SESSION_CLEANUP_LOCKS", {})


@pytest.mark.anyio
async def test_reset_ready_removes_only_current_pool_and_all_results(isolated):
    _, first = await submit([upload("resume.png", image())])
    rid = first["items"][0]["resume_id"]
    other = "SESSION_" + "B" * 32
    other_rid = "RESUME_OTHER.png"
    gateway.ACTIVE_SESSIONS[other] = {"created_at": 1, "last_seen": 1}
    gateway.RESUME_SESSION_OWNERS[other_rid] = other
    gateway.RESUME_SOURCE_FILENAMES[other_rid] = "other.png"
    gateway.OCR_BYPASS_RESUME_IDS.add(other_rid)
    (isolated / other_rid).write_bytes(image(color="black"))
    gateway.ACTIVE_TASKS["TASK_OLD"] = {"session_id":TEST_SESSION_ID,"is_done":True,"status":"succeeded"}
    gateway.ACTIVE_TASKS["TASK_OTHER"] = {"session_id":other,"is_done":True,"status":"succeeded"}
    gateway.EXTRACTION_CACHE[(TEST_SESSION_ID,"a","v1")] = {"old":True}
    gateway.EXTRACTION_CACHE[(other,"b","v1")] = {"keep":True}
    response = await gateway.reset_browser_session(TEST_SESSION_ID, make_request("/reset"))
    assert response.status_code == 200
    assert response_body(response)["data"] == {"session_id":TEST_SESSION_ID,"status":"ready"}
    assert TEST_SESSION_ID in gateway.ACTIVE_SESSIONS
    assert not (isolated / rid).exists()
    assert (isolated / other_rid).exists()
    assert gateway.OCR_BYPASS_RESUME_IDS == {other_rid}
    assert set(gateway.ACTIVE_TASKS) == {"TASK_OTHER"}
    assert not gateway.ACTIVE_BATCHES
    assert list(gateway.EXTRACTION_CACHE) == [(other,"b","v1")]
    assert rid not in gateway.RESUME_FILE_HASHES
    with pytest.raises(HTTPException): await gateway.view_original_document(rid, make_request("/original"))
    _, new = await submit([upload("same-again.png", image())])
    assert new["duplicate_count"] == 0 and new["succeeded"] == 1
    assert new["items"][0]["resume_id"] != rid


@pytest.mark.anyio
async def test_reset_waits_for_current_call_blocks_writes_and_keeps_heartbeat(isolated, monkeypatch):
    _, batch = await submit([upload("resume.png", image())])
    rid = batch["items"][0]["resume_id"]
    finish = asyncio.Event()
    running = asyncio.create_task(finish.wait())
    gateway.ACTIVE_PIPELINE_TASKS["TASK_RUNNING"] = running
    task = {"session_id":TEST_SESSION_ID,"is_done":False,"status":"running","active_resume_id":rid}
    gateway.ACTIVE_TASKS["TASK_RUNNING"] = task
    cancel = AsyncMock()
    monkeypatch.setattr(gateway.AIModelClient, "cancel_inference", cancel)
    response = await gateway.reset_browser_session(TEST_SESSION_ID, make_request("/reset"))
    assert response.status_code == 202 and task["stop_requested"] is True
    cancel.assert_awaited_once_with(rid)
    assert (isolated / rid).exists() and not running.done()
    assert response_body(await gateway.get_session_reset_status(TEST_SESSION_ID, make_request("/reset")))["data"]["status"] == "resetting"
    assert (await gateway.heartbeat_browser_session(TEST_SESSION_ID, make_request("/heartbeat"))).status_code == 200
    response = await gateway.upload_database(make_request("/upload"), BackgroundTasks(), [upload("new.png",image())])
    assert response.status_code == 409 and response_body(response)["error"]["type"] == "SESSION_RESETTING"
    response = await gateway.submit_task(gateway.TaskSubmitRequest(jd_text="Engineer"), BackgroundTasks(),make_request("/submit"))
    assert response.status_code == 409
    finish.set(); await running
    gateway.ACTIVE_PIPELINE_TASKS.pop("TASK_RUNNING")
    task["is_done"] = True
    assert await gateway.cleanup_session(TEST_SESSION_ID, keep_session=True)
    assert not (isolated / rid).exists()
    assert gateway.touch_session(TEST_SESSION_ID)


@pytest.mark.anyio
async def test_reset_waits_for_receiving_batch_and_stops_its_worker(isolated):
    background = BackgroundTasks()
    response = await gateway.upload_database(make_request("/upload"), background,[upload("image.png", image())])
    batch_id = response_body(response)["data"]["batch_id"]
    assert (await gateway.reset_browser_session(TEST_SESSION_ID, make_request("/reset"))).status_code == 202
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["cleanup_after"] is None
    await background()
    assert gateway.ACTIVE_BATCHES[batch_id]["status"] == "failed"
    assert await gateway.cleanup_session(TEST_SESSION_ID, keep_session=True)
    assert not list(isolated.glob(".upload-*"))
    assert not list(isolated.glob("RESUME_*"))


@pytest.mark.anyio
async def test_reset_does_not_claim_ready_when_file_delete_fails(isolated):
    _, batch = await submit([upload("image.png",image())])
    rid = batch["items"][0]["resume_id"]
    remove = gateway.os.remove
    def fail_owned(path):
        if Path(path).name == rid: raise PermissionError("file locked")
        return remove(path)
    with patch.object(gateway.os, "remove", side_effect=fail_owned):
        response = await gateway.reset_browser_session(TEST_SESSION_ID,make_request("/reset"))
    assert response.status_code == 202
    assert (isolated/rid).exists() and gateway.RESUME_SESSION_OWNERS[rid] == TEST_SESSION_ID
    assert await gateway.cleanup_session(TEST_SESSION_ID,keep_session=True)
    assert not (isolated/rid).exists()


@pytest.mark.anyio
async def test_reset_authentication_empty_pool_idempotence_and_timer(isolated):
    assert (await gateway.reset_browser_session(TEST_SESSION_ID,make_request("/reset", ""))).status_code == 401
    assert (await gateway.reset_browser_session("SESSION_"+"C"*32,make_request("/reset"))).status_code == 404
    assert (await gateway.reset_browser_session(TEST_SESSION_ID,make_request("/reset"))).status_code == 200
    assert (await gateway.reset_browser_session(TEST_SESSION_ID,make_request("/reset"))).status_code == 200
    gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"] = True
    # A heartbeat never turns a pending reset into ordinary expiry or cancels it.
    gateway.touch_session(TEST_SESSION_ID)
    with patch.object(gateway.asyncio,"sleep",AsyncMock(side_effect=[None,asyncio.CancelledError])):
        with pytest.raises(asyncio.CancelledError): await gateway.session_cleanup_loop()
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"] is False


@pytest.mark.anyio
async def test_reset_does_not_wait_for_other_sessions_index_lock(isolated):
    await gateway.S1_ENGINE_LOCK.acquire()
    try:
        response = await gateway.reset_browser_session(TEST_SESSION_ID,make_request("/reset"))
        assert response.status_code == 202
    finally:
        gateway.S1_ENGINE_LOCK.release()
    assert await gateway.cleanup_session(TEST_SESSION_ID,keep_session=True)
    # A stale scheduled cleanup is harmless once the pool is ready again.
    _, batch = await submit([upload("new.png",image())])
    rid = batch["items"][0]["resume_id"]
    assert await gateway.cleanup_session(TEST_SESSION_ID,keep_session=True)
    assert (isolated/rid).exists()


@pytest.mark.anyio
async def test_reset_dequeues_own_task_without_waiting_for_other_models(isolated, monkeypatch):
    monkeypatch.setattr(gateway,"TASK_EXECUTION_SEMAPHORE",asyncio.Semaphore(0))
    task_id, _ = gateway.create_task_record("Engineer", 5,session_id=TEST_SESSION_ID)
    runner = asyncio.create_task(gateway.run_pipeline_controlled(task_id,"Engineer",5))
    await asyncio.sleep(0)
    response = await gateway.reset_browser_session(TEST_SESSION_ID,make_request("/reset"))
    assert response.status_code == 202
    await runner
    assert gateway.ACTIVE_TASKS[task_id]["status"] == "cancelled"
    assert await gateway.cleanup_session(TEST_SESSION_ID,keep_session=True)


@pytest.mark.anyio
async def test_http_reset_status_capability_and_write_gate(isolated):
    headers = {gateway.SESSION_HEADER: TEST_SESSION_ID}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app),base_url="http://test") as client:
        capability = await client.get("/api/v1/system/capabilities")
        assert capability.json()["data"]["session_reset_supported"] is True
        response = await client.post(f"/api/v1/session/{TEST_SESSION_ID}/reset",headers=headers)
        assert response.status_code == 200 and response.json()["data"]["status"] == "ready"
        gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"] = True
        for path in ("/api/v1/task/submit", "/api/v1/database/upload", "/api/v1/task/retry/TASK_OLD"):
            response = await client.post(path,headers=headers)
            assert response.status_code == 409
            assert response.json()["error"]["type"] == "SESSION_RESETTING"
        response = await client.get(f"/api/v1/session/{TEST_SESSION_ID}/reset",headers=headers)
        assert response.json()["data"]["status"] == "resetting"


@pytest.mark.anyio
async def test_late_upload_body_cannot_enter_pool_after_reset_completed(isolated):
    started, resume_body = asyncio.Event(), asyncio.Event()
    async def delayed_body():
        yield b'--test\r\nContent-Disposition: form-data; name="files"; filename="late.png"\r\nContent-Type: image/png\r\n\r\n'
        started.set()
        await resume_body.wait()
        yield image()
        yield b'\r\n--test--\r\n'
    headers = {gateway.SESSION_HEADER: TEST_SESSION_ID}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app),base_url="http://test") as client:
        pending = asyncio.create_task(client.post("/api/v1/database/upload",
            headers={**headers,"content-type":"multipart/form-data; boundary=test"},content=delayed_body()))
        await started.wait()
        reset = await client.post(f"/api/v1/session/{TEST_SESSION_ID}/reset",headers=headers)
        assert reset.status_code == 200
        resume_body.set()
        late = await pending
        assert late.status_code == 409
        assert late.json()["error"]["type"] == "REQUEST_SUPERSEDED"
        assert not list(isolated.glob("RESUME_*"))
        assert not gateway.ACTIVE_BATCHES
        _, fresh = await submit([upload("new.png",image())])
        assert fresh["succeeded"] == 1


@pytest.mark.anyio
async def test_reset_runtime_write_failure_stays_pending_and_restart_hides_old_results(isolated, monkeypatch):
    monkeypatch.setattr(gateway, "RUNTIME_STATE_PATH", str(isolated / "runtime.json"))
    monkeypatch.setattr(gateway, "persist_runtime_state", REAL_PERSIST_RUNTIME_STATE)
    gateway.ACTIVE_TASKS["TASK_OLD"] = {
        "session_id": TEST_SESSION_ID, "is_done": True, "status": "succeeded",
        "result": {"top_candidates": [{"resume_id": "RESUME_OLD.pdf"}]},
    }
    gateway.persist_runtime_state()
    original_save = gateway.save_runtime_state
    with patch.object(gateway, "save_runtime_state", side_effect=OSError("disk full")):
        response = await gateway.reset_browser_session(TEST_SESSION_ID, make_request("/reset"))
    assert response.status_code == 503
    assert response_body(response)["error"]["type"] == "SESSION_RESET_INCOMPLETE"
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"] is True
    gateway.ACTIVE_TASKS.clear()
    gateway._restore_runtime_state()
    gateway._restore_session_state()
    assert "TASK_OLD" not in gateway.ACTIVE_TASKS
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"] is True
    assert await gateway.cleanup_session(TEST_SESSION_ID, keep_session=True)
    assert not gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"]
    assert original_save is gateway.save_runtime_state


@pytest.mark.anyio
async def test_reset_requires_durable_intent_before_deleting_files(isolated):
    _, batch = await submit([upload("image.png", image())])
    rid = batch["items"][0]["resume_id"]
    with patch.object(gateway, "save_session_state", side_effect=OSError("disk full")):
        response = await gateway.reset_browser_session(TEST_SESSION_ID, make_request("/reset"))
    assert response.status_code == 503
    assert (isolated / rid).exists()
    assert gateway.RESUME_SESSION_OWNERS[rid] == TEST_SESSION_ID
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"]
    assert await gateway.cleanup_session(TEST_SESSION_ID, keep_session=True)


@pytest.mark.anyio
async def test_reset_final_session_write_failure_does_not_unlock(isolated, monkeypatch):
    monkeypatch.setattr(gateway, "RUNTIME_STATE_PATH", str(isolated / "runtime.json"))
    monkeypatch.setattr(gateway, "persist_runtime_state", REAL_PERSIST_RUNTIME_STATE)
    gateway.ACTIVE_TASKS["TASK_OLD"] = {"session_id": TEST_SESSION_ID, "is_done": True, "status": "succeeded"}
    gateway.persist_runtime_state()
    save = gateway.save_session_state
    calls = 0
    def fail_ready(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("final write failed")
        return save(*args, **kwargs)
    with patch.object(gateway, "save_session_state", side_effect=fail_ready):
        response = await gateway.reset_browser_session(TEST_SESSION_ID, make_request("/reset"))
    assert response.status_code == 503
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"]
    gateway._restore_runtime_state()
    gateway._restore_session_state()
    assert not gateway.ACTIVE_TASKS
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["resetting"]
    assert await gateway.cleanup_session(TEST_SESSION_ID, keep_session=True)


@pytest.mark.anyio
@pytest.mark.parametrize("state", ["queued", "running"])
@pytest.mark.parametrize("kind,reason", [("batch", "UPLOAD_BATCH_RUNNING"), ("task", "TASK_ALREADY_RUNNING")])
async def test_legacy_retry_respects_same_session_busy_gate(isolated, state, kind, reason):
    gateway.ACTIVE_TASKS["TASK_FAILED"] = {"session_id": TEST_SESSION_ID, "status": "failed",
        "is_done": True, "error": {"retryable": True}, "request": {"jd_text": "Engineer", "target_count": 5}}
    records = gateway.ACTIVE_BATCHES if kind == "batch" else gateway.ACTIVE_TASKS
    records["BUSY"] = {"session_id": TEST_SESSION_ID, "status": state}
    background = BackgroundTasks()
    response = await gateway.retry_task("TASK_FAILED", background, make_request("/retry"))
    assert response.status_code == 409
    assert response_body(response)["error"]["type"] == reason
    assert not background.tasks
    assert not any(task.get("retry_of") for task in gateway.ACTIVE_TASKS.values())
