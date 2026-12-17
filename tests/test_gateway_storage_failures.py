import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from test_gateway_contract import gateway, make_request, response_body, TEST_SESSION_ID


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def state(monkeypatch):
    for name in ("ACTIVE_TASKS", "ACTIVE_BATCHES", "ACTIVE_PIPELINE_TASKS", "ACTIVE_SESSIONS", "RESUME_SESSION_OWNERS"):
        monkeypatch.setattr(gateway, name, {})
    gateway.ACTIVE_SESSIONS[TEST_SESSION_ID] = {"last_seen": time.time(), "cleanup_after": None}
    monkeypatch.setattr(gateway, "PERSISTENCE_FAILURES", set())
    monkeypatch.setattr(gateway, "PERSISTENCE_SAVE_LOCK", threading.RLock())
    monkeypatch.setattr(gateway, "TASK_EXECUTION_SEMAPHORE", asyncio.Semaphore(1))
    runtime, session = Mock(), Mock()
    monkeypatch.setattr(gateway, "save_runtime_state", runtime)
    monkeypatch.setattr(gateway, "save_session_state", session)
    monkeypatch.setattr(gateway, "collect_service_status", AsyncMock(return_value={
        "gateway": "up", "recall": "up", "ocr": "up", "decision": "up"}))
    return SimpleNamespace(runtime=runtime, session=session)


@pytest.mark.anyio
async def test_failed_snapshots_degrade_health_until_both_failed_stores_recover(state):
    state.runtime.side_effect = OSError("private disk path")
    state.session.side_effect = OSError("private disk path")
    gateway.persist_runtime_state()
    gateway.persist_session_state()
    health = await gateway.get_system_health(make_request("/health"))
    assert health.status_code == 503
    assert response_body(health)["error"]["type"] == "PERSISTENCE_UNAVAILABLE"
    assert response_body(health)["data"]["services"]["gateway"] == "down"
    assert "gateway" in response_body(health)["data"]["unavailable_services"]
    assert "private disk path" not in health.body.decode()
    state.runtime.side_effect = None
    await gateway.run_local_work(gateway.retry_pending_state)
    assert gateway.PERSISTENCE_FAILURES == {"session"}
    assert (await gateway.get_system_health(make_request("/health"))).status_code == 503
    state.session.side_effect = None
    await gateway.run_local_work(gateway.retry_pending_state)
    assert gateway.PERSISTENCE_FAILURES == set()
    health = await gateway.get_system_health(make_request("/health"))
    assert health.status_code == 200
    assert response_body(health)["data"]["services"]["gateway"] == "up"


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["session", "submit", "retry"])
async def test_http_admission_failure_returns_503_without_new_record_or_background_work(state, monkeypatch, operation):
    background = AsyncMock()
    monkeypatch.setattr(gateway, "run_pipeline_controlled", background)
    if operation == "session":
        state.session.side_effect = OSError("disk full")
        url, payload = "/api/v1/session", None
    else:
        state.runtime.side_effect = OSError("disk full")
        url, payload = "/api/v1/task/submit", {"jd_text": "Engineer", "target_count": 5}
        if operation == "retry":
            gateway.ACTIVE_TASKS["TASK_OLD"] = {"status": "failed", "session_id": TEST_SESSION_ID,
                "error": {"retryable": True}, "request": payload}
            url, payload = "/api/v1/task/retry/TASK_OLD", None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://test") as client:
        response = await client.post(url, json=payload, headers={gateway.SESSION_HEADER: TEST_SESSION_ID})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "PERSISTENCE_UNAVAILABLE"
    assert set(gateway.ACTIVE_SESSIONS) == {TEST_SESSION_ID}
    assert set(gateway.ACTIVE_TASKS) == ({"TASK_OLD"} if operation == "retry" else set())
    background.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["heartbeat", "release"])
async def test_lease_registration_cannot_claim_success_on_disk_failure(state, operation):
    state.session.side_effect = OSError("disk full")
    previous = gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["cleanup_after"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/session/{TEST_SESSION_ID}/{operation}")
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "PERSISTENCE_UNAVAILABLE"
    if operation == "release":
        assert gateway.ACTIVE_SESSIONS[TEST_SESSION_ID]["cleanup_after"] == previous


@pytest.mark.anyio
async def test_terminal_save_failure_never_exposes_success_or_completed_event(state):
    task_id, task = gateway.create_task_record("Engineer", 5, session_id=TEST_SESSION_ID)
    state.runtime.side_effect = OSError("disk full")
    with pytest.raises(gateway.StatePersistenceError):
        gateway.update_task_record(task_id, status="succeeded", is_done=True, results=[{"unsafe": "uncommitted"}])
    assert task["status"] == "failed" and task["is_done"] is True
    assert task["results"] == []
    assert task["error"]["type"] == "PERSISTENCE_UNAVAILABLE"
    terminal = gateway.build_terminal_event(task_id, task, event_id="1")
    assert "event: failed" in terminal and "event: completed" not in terminal
    result = await gateway.get_task_result(task_id, make_request("/result"))
    assert result.status_code == 503
    state.runtime.side_effect = None
    gateway.retry_pending_state()
    assert (await gateway.get_task_result(task_id, make_request("/result"))).status_code == 503


@pytest.mark.anyio
async def test_storage_failure_before_worker_start_never_calls_models_and_releases_slot(state, monkeypatch):
    task_id, task = gateway.create_task_record("Engineer", 5, session_id=TEST_SESSION_ID)
    state.runtime.side_effect = OSError("disk full")
    vision, decision = AsyncMock(), AsyncMock()
    monkeypatch.setattr(gateway.AIModelClient, "call_vision_service", vision)
    monkeypatch.setattr(gateway.AIModelClient, "call_decision_service", decision)
    await gateway.run_pipeline_controlled(task_id, "Engineer", 5)
    assert task["status"] == "failed"
    assert task["error"]["type"] == "PERSISTENCE_UNAVAILABLE"
    assert gateway.ACTIVE_PIPELINE_TASKS == {}
    assert not gateway.TASK_EXECUTION_SEMAPHORE.locked()
    vision.assert_not_awaited()
    decision.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["task", "batch"])
async def test_success_read_requires_durable_checkpoint_and_keeps_authorization_first(state, kind):
    gateway.ACTIVE_TASKS["TASK_ONE"] = {"status": "succeeded", "session_id": TEST_SESSION_ID, "results": []}
    gateway.ACTIVE_BATCHES["BATCH_ONE"] = {"status": "succeeded", "session_id": TEST_SESSION_ID,
        "total": 1, "processed": 1, "succeeded": 1, "failed": 0, "errors": []}
    url = "/api/v1/task/result/TASK_ONE" if kind == "task" else "/api/v1/database/batch/BATCH_ONE"
    state.runtime.side_effect = OSError("disk full")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://test") as client:
        response = await client.get(url, headers={gateway.SESSION_HEADER: TEST_SESSION_ID})
        assert response.status_code == 503
        assert response.json()["error"]["type"] == "PERSISTENCE_UNAVAILABLE"
        assert (await client.get(url)).status_code == 401
        other = "SESSION_" + "B" * 32
        gateway.ACTIVE_SESSIONS[other] = {"last_seen": time.time()}
        assert (await client.get(url, headers={gateway.SESSION_HEADER: other})).status_code == 404
        state.runtime.side_effect = None
        gateway.retry_pending_state()
        assert (await client.get(url, headers={gateway.SESSION_HEADER: TEST_SESSION_ID})).status_code == 200


@pytest.mark.anyio
async def test_cleanup_loop_retries_only_dirty_state_without_replaying_work(state, monkeypatch):
    state.runtime.side_effect = OSError("disk full")
    gateway.persist_runtime_state()
    state.runtime.side_effect = None
    calls = 0

    async def tick(_):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise asyncio.CancelledError()

    monkeypatch.setattr(gateway.asyncio, "sleep", tick)
    with pytest.raises(asyncio.CancelledError):
        await gateway.session_cleanup_loop()
    assert gateway.PERSISTENCE_FAILURES == set()
    assert state.runtime.call_count == 2
    assert state.session.call_count == 0
    assert gateway.ACTIVE_PIPELINE_TASKS == {}


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["task", "batch"])
async def test_publication_rechecks_other_store_failure_during_runtime_checkpoint(state, kind):
    gateway.ACTIVE_TASKS["TASK_ONE"] = {"status": "succeeded", "session_id": TEST_SESSION_ID, "results": []}
    gateway.ACTIVE_BATCHES["BATCH_ONE"] = {"status": "succeeded", "session_id": TEST_SESSION_ID,
        "total": 1, "processed": 1, "succeeded": 1, "failed": 0, "errors": []}
    state.session.side_effect = OSError("session disk failure during runtime publication")
    state.runtime.side_effect = lambda *args, **kwargs: gateway.persist_session_state()
    if kind == "task":
        response = await gateway.get_task_result("TASK_ONE", make_request("/result"))
    else:
        response = await gateway.get_batch_status("BATCH_ONE", make_request("/batch"))
    assert response.status_code == 503
    assert response_body(response)["error"]["type"] == "PERSISTENCE_UNAVAILABLE"
    assert gateway.PERSISTENCE_FAILURES == {"session"}


def test_save_and_health_flags_are_serialized_so_old_success_cannot_clear_new_failure(state):
    first_entered, release, second_entered = threading.Event(), threading.Event(), threading.Event()
    calls = 0

    def write(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            release.wait(2)
        else:
            second_entered.set()
            raise OSError("newer failure")

    state.runtime.side_effect = write
    first = threading.Thread(target=gateway.persist_runtime_state)
    second = threading.Thread(target=gateway.persist_runtime_state)
    first.start()
    assert first_entered.wait(1)
    second.start()
    try:
        assert not second_entered.wait(0.1)
    finally:
        release.set()
        first.join(2)
        second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert gateway.PERSISTENCE_FAILURES == {"runtime"}
