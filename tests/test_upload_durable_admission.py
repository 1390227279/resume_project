from pathlib import Path

import pytest
from fastapi import BackgroundTasks

from test_gateway_contract import gateway, make_request, TEST_SESSION_ID
from test_upload_v2 import isolated, anyio_backend, upload, image
from src.api import upload_v2
from src.api.session_store import load_session_state


class SimulatedCrash(BaseException):
    pass


async def prepare():
    background = BackgroundTasks()
    response = await gateway.upload_database(make_request("/api/v1/database/upload"), background,
                                             [upload("candidate.png", image())])
    assert response.status_code == 202
    return background.tasks[0].args


@pytest.mark.anyio
async def test_crash_at_raw_move_has_durable_owner_and_metadata(isolated, monkeypatch):
    context, batch_id, sources, directory, cfg = await prepare()
    real_replace = upload_v2.os.replace
    moved = []
    def crash_after_move(source, target):
        target = Path(target)
        if target.name.startswith("RESUME_"):
            sessions, owners = load_session_state(gateway.SESSION_STATE_PATH)
            assert owners[target.name] == TEST_SESSION_ID
            assert sessions[TEST_SESSION_ID]["resume_metadata"][target.name]["source_relative_path"] == "candidate.png"
            real_replace(source, target)
            moved.append(target)
            raise SimulatedCrash()
        return real_replace(source, target)
    monkeypatch.setattr(upload_v2.os, "replace", crash_after_move)
    with pytest.raises(SimulatedCrash):
        upload_v2.process_sync(context, batch_id, sources, directory, cfg)
    assert moved[0].read_bytes() == image()
    sessions, owners = load_session_state(gateway.SESSION_STATE_PATH)
    assert owners[moved[0].name] == TEST_SESSION_ID
    # Recover only the saved owners, as a restarted process would do.
    gateway.RESUME_SESSION_OWNERS.clear(); gateway.RESUME_SESSION_OWNERS.update(owners)
    gateway.ACTIVE_SESSIONS.clear(); gateway.ACTIVE_SESSIONS.update(sessions)
    gateway.ACTIVE_BATCHES.clear()
    assert await gateway.cleanup_session(TEST_SESSION_ID)
    assert not moved[0].exists()


@pytest.mark.anyio
async def test_failed_intent_save_never_moves_raw_file(isolated, monkeypatch):
    original = gateway.persist_session_state
    def fail_intent(*, strict=False):
        if strict: raise OSError("disk full before move")
        return original()
    monkeypatch.setattr(gateway, "persist_session_state", fail_intent)
    context, batch_id, sources, directory, cfg = await prepare()
    upload_v2.process_sync(context, batch_id, sources, directory, cfg)
    assert list(isolated.glob("RESUME_*")) == []
    assert gateway.RESUME_SESSION_OWNERS == {}
    assert gateway.ACTIVE_BATCHES[batch_id]["status"] == "failed"
    assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID].get("resume_metadata", {}) == {}


@pytest.mark.anyio
async def test_failed_upload_cleanup_keeps_owner_until_unlink_succeeds(isolated, monkeypatch):
    context, batch_id, sources, directory, cfg = await prepare()
    upload_v2.process_sync(context, batch_id, sources, directory, cfg)
    rid = next(iter(gateway.RESUME_SESSION_OWNERS))
    raw = isolated / rid
    saved = upload_v2.SavedUpload("candidate.png", rid, str(raw), raw.stat().st_size, "a" * 64)
    real_remove = gateway.os.remove
    def fail_raw(path):
        if str(path) == str(raw): raise PermissionError("in use")
        return real_remove(path)
    with monkeypatch.context() as scoped:
        scoped.setattr(gateway.os, "remove", fail_raw)
        gateway._cleanup_unexpected_upload_batch(batch_id, [saved])
    assert raw.is_file()
    _, owners = load_session_state(gateway.SESSION_STATE_PATH)
    assert owners[rid] == TEST_SESSION_ID
    gateway.ACTIVE_BATCHES.clear()
    assert await gateway.cleanup_session(TEST_SESSION_ID)
    assert not raw.exists()
