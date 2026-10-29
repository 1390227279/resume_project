"""Request identity recovery uses temporary uploads and no model dependencies."""
import asyncio
import json

import pytest
from fastapi import BackgroundTasks

from test_upload_v2 import isolated, image, upload
from test_gateway_contract import gateway, make_request, response_body, TEST_SESSION_ID
from src.api.runtime_state_store import load_runtime_state
from src.api import upload_v2


@pytest.fixture
def anyio_backend():
    return "asyncio"


TOKEN = "a" * 32


def request(token=TOKEN, session=TEST_SESSION_ID):
    value = make_request("/api/v1/database/upload", session)
    if token is not None:
        value.scope["headers"].append((b"x-upload-request-id", token.encode()))
    return value


@pytest.mark.anyio
async def test_lookup_recovers_accepted_request_and_duplicate_post_is_not_rescheduled(isolated):
    assert upload_v2.capabilities(gateway)["upload_request_recovery_supported"] is True
    background = BackgroundTasks()
    response = await gateway.upload_database(request(), background, [upload("one.png", image())])
    assert response.status_code == 202
    batch_id = response_body(response)["data"]["batch_id"]
    lookup = await gateway.get_upload_request_status(TOKEN, make_request("/lookup"))
    assert lookup.status_code == 200
    assert response_body(lookup)["data"]["batch_id"] == batch_id
    assert response_body(lookup)["data"]["status"] == "queued"
    assert response_body(lookup)["data"]["total_is_final"] is False
    duplicate_tasks = BackgroundTasks()
    duplicate = await gateway.upload_database(request(), duplicate_tasks, [upload("again.png", image())])
    assert duplicate.status_code == 409
    assert response_body(duplicate)["error"]["type"] == "UPLOAD_REQUEST_ALREADY_EXISTS"
    assert len(gateway.ACTIVE_BATCHES) == 1
    assert len(duplicate_tasks.tasks) == 0
    await background()
    final = response_body(await gateway.get_upload_request_status(TOKEN, make_request("/lookup")))["data"]
    assert final["status"] == "succeeded" and final["succeeded"] == 1
    assert len(list(isolated.glob("RESUME_*"))) == 1


@pytest.mark.anyio
async def test_request_binding_is_durable_before_read_and_survives_restart(isolated, monkeypatch):
    path = isolated / "runtime.json"
    monkeypatch.setattr(gateway, "RUNTIME_STATE_PATH", str(path))
    monkeypatch.setattr(gateway, "persist_runtime_state", lambda **kwargs: gateway.save_runtime_state(
        str(path), gateway.ACTIVE_TASKS, gateway.ACTIVE_BATCHES))
    entered, release = asyncio.Event(), asyncio.Event()
    original = upload("one.png", image())
    read = original.read

    async def delayed_read(size):
        entered.set()
        await release.wait()
        return await read(size)

    original.read = delayed_read
    background = BackgroundTasks()
    receive = asyncio.create_task(gateway.upload_database(request(), background, [original]))
    await entered.wait()
    saved = json.loads(path.read_text())
    saved_batch = next(iter(saved["batches"].values()))
    assert saved_batch["upload_request_id"] == TOKEN
    assert saved_batch["session_id"] == TEST_SESSION_ID
    early = response_body(await gateway.get_upload_request_status(TOKEN, make_request("/lookup")))["data"]
    assert early["status"] == "running" and early["total_is_final"] is False
    release.set()
    assert (await receive).status_code == 202
    # Simulate restoring persisted metadata with indexing not yet started.
    gateway.ACTIVE_BATCHES.clear()
    gateway._restore_runtime_state()
    restored = response_body(await gateway.get_upload_request_status(TOKEN, make_request("/lookup")))["data"]
    assert restored["status"] == "failed"
    assert restored["errors"][-1]["reason"] == "SERVICE_RESTARTED"
    _, batches = load_runtime_state(str(path))
    assert next(iter(batches.values()))["upload_request_id"] == TOKEN


@pytest.mark.anyio
async def test_failed_admission_remains_discoverable_and_disk_failure_never_schedules(isolated, monkeypatch):
    background = BackgroundTasks()
    rejected = await gateway.upload_database(request(), background, [upload("bad.txt", b"bad")])
    assert rejected.status_code == 422
    failed = response_body(await gateway.get_upload_request_status(TOKEN, make_request("/lookup")))["data"]
    assert failed["status"] == "failed" and failed["total_is_final"] is True
    assert failed["items"][0]["reason"] == "UNSUPPORTED_FILE_TYPE"
    assert background.tasks == []

    def cannot_save(**kwargs):
        if kwargs.get("strict"):
            raise OSError("disk full")

    monkeypatch.setattr(gateway, "persist_runtime_state", cannot_save)
    next_background = BackgroundTasks()
    with pytest.raises(OSError):
        await gateway.upload_database(request("b" * 32), next_background, [upload("one.png", image())])
    assert next_background.tasks == []
    assert not list(isolated.glob(".upload-*"))
    assert not list(isolated.glob("RESUME_*"))


@pytest.mark.anyio
async def test_lookup_is_session_scoped_with_precise_error_contract(isolated):
    gateway.ACTIVE_BATCHES["BATCH_OTHER"] = {"session_id": "OTHER", "upload_request_id": TOKEN}
    missing = await gateway.get_upload_request_status(TOKEN, make_request("/lookup"))
    assert missing.status_code == 404
    assert response_body(missing)["error"]["type"] == "UPLOAD_REQUEST_NOT_FOUND"
    invalid = await gateway.get_upload_request_status("../invalid", make_request("/lookup"))
    assert invalid.status_code == 422
    assert response_body(invalid)["error"]["type"] == "INVALID_UPLOAD_REQUEST_ID"
    absent_session = await gateway.get_upload_request_status(TOKEN, make_request("/lookup", ""))
    assert absent_session.status_code == 401
    assert response_body(absent_session)["error"]["type"] == "SESSION_REQUIRED"
    # An identical token in another session does not block this session's submission.
    background = BackgroundTasks()
    response = await gateway.upload_database(request(), background, [upload("one.png", image())])
    assert response.status_code == 202
    await background()


@pytest.mark.anyio
@pytest.mark.parametrize("token", ["", "x" * 32, "A" * 32, "a" * 31])
async def test_invalid_submission_request_id_has_no_side_effects(isolated, token):
    background = BackgroundTasks()
    response = await gateway.upload_database(request(token), background, [upload("one.png", image())])
    assert response.status_code == 422
    assert response_body(response)["error"]["type"] == "INVALID_UPLOAD_REQUEST_ID"
    assert gateway.ACTIVE_BATCHES == {}
    assert background.tasks == []
