"""Timeouts terminate gateway waits without overlapping unknown GPU work."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from src.api.services import ocr_client


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def isolated_client(monkeypatch):
    monkeypatch.setattr(ocr_client.AIModelClient, "_pending_inference", {})
    monkeypatch.setattr(ocr_client.AIModelClient, "DRAIN_TIMEOUT_SECONDS", 0.01)


@pytest.mark.anyio
async def test_stuck_drain_is_bounded_and_blocks_both_services(monkeypatch):
    cls = ocr_client.AIModelClient
    monkeypatch.setattr(cls, "_inference_done", AsyncMock(return_value=False))
    assert await asyncio.wait_for(cls.drain_inference(cls.S2_VISION_URL, "stuck"), 1) is False
    assert (cls.S2_VISION_URL, "stuck") in cls._pending_inference
    with pytest.raises(ocr_client.AIModelServiceError, match="隔离"):
        await cls.call_vision_service("must-not-open.png", "other")
    with pytest.raises(ocr_client.AIModelServiceError, match="隔离"):
        await cls.call_decision_service("JD", "resume", job_id="other")


@pytest.mark.anyio
async def test_confirmed_completion_releases_only_retained_workspace(tmp_path, monkeypatch):
    cls = ocr_client.AIModelClient
    owned, other = tmp_path / "owned", tmp_path / "other"
    owned.mkdir(); other.mkdir()
    (owned / "image.png").write_bytes(b"in-use")
    cls.retain_inference_workspace((cls.S2_VISION_URL, "old"), str(owned))
    monkeypatch.setattr(cls, "_inference_done", AsyncMock(return_value=False))
    with pytest.raises(ocr_client.AIModelServiceError):
        await cls.require_inference_available()
    assert (owned / "image.png").read_bytes() == b"in-use"
    monkeypatch.setattr(cls, "_inference_done", AsyncMock(return_value=True))
    await cls.require_inference_available()
    assert not owned.exists()
    assert other.is_dir()
    assert cls._pending_inference == {}


@pytest.mark.anyio
async def test_completed_drain_does_not_quarantine(monkeypatch):
    cls = ocr_client.AIModelClient
    monkeypatch.setattr(cls, "_inference_done", AsyncMock(return_value=True))
    assert await cls.drain_inference(cls.S3_DECISION_URL, "done") is True
    assert cls._pending_inference == {}


@pytest.mark.anyio
async def test_unreachable_cancel_is_not_proof_worker_stopped(monkeypatch):
    cls = ocr_client.AIModelClient
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): raise httpx.ConnectError("unreachable")
    monkeypatch.setattr(ocr_client.httpx, "AsyncClient", Client)
    assert await cls.drain_inference(cls.S3_DECISION_URL, "unknown") is False
    assert (cls.S3_DECISION_URL, "unknown") in cls._pending_inference


@pytest.mark.anyio
async def test_vision_timeout_exports_pending_identity(monkeypatch):
    cls = ocr_client.AIModelClient
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): raise httpx.ReadTimeout("timeout")
    monkeypatch.setattr(ocr_client.httpx, "AsyncClient", Client)
    with pytest.raises(ocr_client.AIModelServiceError) as caught:
        await cls.call_vision_service("image.png", "vision-timeout")
    assert caught.value.pending_inference == (cls.S2_VISION_URL, "vision-timeout")
    assert caught.value.error_type == "MODEL_SERVICE_UNAVAILABLE"


@pytest.mark.anyio
@pytest.mark.parametrize("service", ["vision", "decision"])
async def test_transport_loss_after_acceptance_also_quarantines(monkeypatch, service):
    cls = ocr_client.AIModelClient
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): raise httpx.ReadError("connection lost after acceptance")
    monkeypatch.setattr(ocr_client.httpx, "AsyncClient", Client)
    if service == "vision":
        url = cls.S2_VISION_URL
        with pytest.raises(ocr_client.AIModelServiceError) as raised:
            await cls.call_vision_service("in-use.png", "disconnected")
        assert raised.value.pending_inference == (url, "disconnected")
    else:
        url = cls.S3_DECISION_URL
        with pytest.raises(ocr_client.AIModelServiceError):
            await cls.call_decision_service("JD", "visible text", job_id="disconnected")
    assert (url, "disconnected") in cls._pending_inference
    with pytest.raises(ocr_client.AIModelServiceError, match="隔离"):
        await cls.require_inference_available()


@pytest.mark.anyio
async def test_gateway_retains_image_until_cancel_is_confirmed(tmp_path, monkeypatch):
    # Same gateway fixture module used by existing model-free API tests.
    from test_gateway_contract import gateway
    rid = "RESUME_AUDIT.png"
    monkeypatch.setattr(gateway, "RAW_RESUME_DIR", str(tmp_path))
    monkeypatch.setattr(gateway, "EXTRACTION_CACHE", {})
    monkeypatch.setattr(gateway, "RESUME_SESSION_OWNERS", {rid: "session"})
    # The gateway contract module substitutes its client during import. Exercise
    # the real quarantine client here, not that existing fixture's loose Mock.
    monkeypatch.setattr(gateway, "AIModelClient", ocr_client.AIModelClient)
    monkeypatch.setattr(gateway, "AIModelServiceError", ocr_client.AIModelServiceError)
    cls = gateway.AIModelClient
    monkeypatch.setattr(cls, "_pending_inference", {})
    pending = (cls.S2_VISION_URL, rid)
    error = gateway.AIModelServiceError("still running")
    error.pending_inference = pending
    monkeypatch.setattr(gateway, "render_document", lambda source, target: Path(target).write_bytes(b"image"))
    vision = AsyncMock(side_effect=error)
    monkeypatch.setattr(cls, "call_vision_service", vision)
    with pytest.raises(gateway.AIModelServiceError):
        await gateway.extract_recalled_resume(rid)
    image = Path(vision.call_args.args[0])
    assert image.read_bytes() == b"image"
    monkeypatch.setattr(cls, "_inference_done", AsyncMock(return_value=True))
    await cls.require_inference_available()
    assert not image.parent.exists()
