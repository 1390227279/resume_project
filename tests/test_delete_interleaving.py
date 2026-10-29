import asyncio

import pytest

from test_gateway_contract import gateway, make_request, response_body, TEST_SESSION_ID
from test_upload_v2 import isolated, anyio_backend, submit, upload, image


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["task", "batch"])
@pytest.mark.parametrize("state", ["queued", "running"])
async def test_waiting_delete_rechecks_new_work_and_preserves_resume(isolated, kind, state):
    _, batch = await submit([upload("resume.png", image())])
    rid = batch["items"][0]["resume_id"]
    original = (isolated / rid).read_bytes()
    await gateway.S1_ENGINE_LOCK.acquire()
    deletion = asyncio.create_task(gateway.delete_database_resume(rid, make_request("/delete")))
    await asyncio.sleep(0)
    assert not deletion.done()
    records = gateway.ACTIVE_TASKS if kind == "task" else gateway.ACTIVE_BATCHES
    records["NEW_WORK"] = {"session_id": TEST_SESSION_ID, "status": state}
    gateway.S1_ENGINE_LOCK.release()
    response = await deletion
    assert response.status_code == 409
    assert response_body(response)["error"]["type"] == "DATABASE_BUSY"
    assert (isolated / rid).read_bytes() == original
    assert gateway.RESUME_SESSION_OWNERS[rid] == TEST_SESSION_ID
    assert rid in gateway.OCR_BYPASS_RESUME_IDS


@pytest.mark.anyio
@pytest.mark.parametrize("change,code,reason", [
    ("expired", 401, "SESSION_REQUIRED"),
    ("closing", 401, "SESSION_REQUIRED"),
    ("resetting", 409, "SESSION_RESETTING"),
    ("generation", 409, "REQUEST_SUPERSEDED"),
])
async def test_waiting_delete_rechecks_session_lifecycle(isolated, change, code, reason):
    _, batch = await submit([upload("resume.png", image())])
    rid = batch["items"][0]["resume_id"]
    request = make_request("/delete")
    request.state.pool_generation = 0
    await gateway.S1_ENGINE_LOCK.acquire()
    deletion = asyncio.create_task(gateway.delete_database_resume(rid, request))
    await asyncio.sleep(0)
    assert not deletion.done()
    if change == "expired": gateway.ACTIVE_SESSIONS.pop(TEST_SESSION_ID)
    elif change == "generation": gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["pool_generation"] = 1
    else: gateway.ACTIVE_SESSIONS[TEST_SESSION_ID][change] = True
    gateway.S1_ENGINE_LOCK.release()
    response = await deletion
    assert response.status_code == code
    assert response_body(response)["error"]["type"] == reason
    assert (isolated / rid).is_file()
    assert gateway.RESUME_SESSION_OWNERS[rid] == TEST_SESSION_ID


@pytest.mark.anyio
async def test_other_session_work_does_not_block_safe_delete(isolated):
    _, batch = await submit([upload("resume.png", image())])
    rid = batch["items"][0]["resume_id"]
    gateway.ACTIVE_TASKS["OTHER"] = {"session_id": "SESSION_" + "B" * 32, "status": "running"}
    response = await gateway.delete_database_resume(rid, make_request("/delete"))
    assert response.status_code == 200
    assert not (isolated / rid).exists()
    assert rid not in gateway.RESUME_SESSION_OWNERS
    assert rid not in gateway.OCR_BYPASS_RESUME_IDS
