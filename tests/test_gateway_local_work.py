import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_gateway_contract import gateway, make_request, response_body


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_count", [1, 2])
async def test_render_is_off_loop_and_cancellation_retains_inputs_until_native_exit(monkeypatch, tmp_path, cancel_count):
    entered, release = threading.Event(), threading.Event()
    observed = {}
    loop_thread = threading.get_ident()
    watchdog = threading.Timer(3, release.set)
    watchdog.start()

    def render(source, target):
        observed.update(thread=threading.get_ident(), directory=Path(target).parent)
        entered.set()
        release.wait()
        Path(target).write_text("synthetic")

    monkeypatch.setattr(gateway, "RAW_RESUME_DIR", str(tmp_path))
    monkeypatch.setattr(gateway, "EXTRACTION_CACHE", {})
    monkeypatch.setattr(gateway, "render_document", render)
    vision = AsyncMock()
    monkeypatch.setattr(gateway.AIModelClient, "call_vision_service", vision)
    pending = asyncio.create_task(gateway.extract_recalled_resume("synthetic.png"))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert observed["thread"] != loop_thread
        assert response_body(await gateway.get_system_capabilities(make_request("/caps")))["data"]["target_count_max"] == 25
        pending.cancel()
        await asyncio.sleep(0)
        assert not pending.done()
        assert observed["directory"].is_dir()
        assert not vision.await_count
        for _ in range(cancel_count - 1):
            pending.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not pending.done()
            assert observed["directory"].is_dir()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not observed["directory"].exists()
    finally:
        release.set()
        watchdog.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.anyio
async def test_recall_worker_cancellation_keeps_index_lock_until_exit(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    observed = []
    watchdog = threading.Timer(3, release.set)
    watchdog.start()
    lock = asyncio.Lock()

    def encode(texts):
        observed.append(threading.get_ident())
        entered.set()
        release.wait()
        return SimpleNamespace(numpy=lambda: "vector")

    search = []
    monkeypatch.setattr(gateway.S1Engine, "vectorizer", SimpleNamespace(encode=encode))
    monkeypatch.setattr(gateway.S1Engine, "faiss_engine", SimpleNamespace(
        doc_ids=list(range(40)), search=lambda vector, top_k: search.append((vector, top_k)) or []))

    async def recall():
        async with lock:
            return await gateway.run_local_work(gateway.query_recall, "full JD")

    pending = asyncio.create_task(recall())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert observed == [observed[0]] and observed[0] != threading.get_ident()
        pending.cancel()
        await asyncio.sleep(0)
        assert lock.locked() and not pending.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not lock.locked()
        assert search == [("vector", 40)]
    finally:
        release.set()
        watchdog.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.anyio
async def test_pdf_native_read_and_render_use_worker_threads(monkeypatch):
    threads = []
    monkeypatch.setattr(gateway, "EXTRACTION_CACHE", {})
    monkeypatch.setattr(gateway.S1Engine, "extractor", SimpleNamespace(
        extract_text=lambda path: threads.append(threading.get_ident()) or "native text"))
    monkeypatch.setattr(gateway, "render_document", lambda *args: threads.append(threading.get_ident()))
    monkeypatch.setattr(gateway.AIModelClient, "call_vision_service", AsyncMock(return_value=
        gateway.S2ExtractionResult(parse_source="qwen_fallback", raw_text="visible text")))
    result = await gateway.extract_recalled_resume("synthetic.pdf")
    assert len(threads) == 2 and all(identity != threading.get_ident() for identity in threads)
    assert result["raw_text"] == "visible text"


@pytest.mark.anyio
async def test_actual_pipeline_recall_does_not_encode_on_event_loop(monkeypatch):
    threads = []
    task = {"session_id": "S", "request": {"resume_ids": ["R"]}, "status": "queued", "results": []}
    monkeypatch.setattr(gateway, "ACTIVE_TASKS", {"TASK_LOCAL": task})
    monkeypatch.setattr(gateway, "RESUME_SESSION_OWNERS", {"R": "S"})
    monkeypatch.setattr(gateway, "OCR_BYPASS_RESUME_IDS", set())
    monkeypatch.setattr(gateway, "persist_runtime_state", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "S1_ENGINE_LOCK", asyncio.Lock())
    monkeypatch.setattr(gateway.S1Engine, "vectorizer", SimpleNamespace(encode=lambda texts:
        threads.append(threading.get_ident()) or SimpleNamespace(numpy=lambda: "query")))
    monkeypatch.setattr(gateway.S1Engine, "faiss_engine", SimpleNamespace(doc_ids=["R"], search=lambda *args, **kwargs: []))
    await gateway.pipeline_worker("TASK_LOCAL", "full JD", 5)
    assert len(threads) == 1 and threads[0] != threading.get_ident()
    assert task["status"] == "failed"
    assert task["results"] == []
