import pytest
from unittest.mock import patch
from src.api import system_status

class FakeResponse:
    def __init__(self, data): self.data = data
    def raise_for_status(self): pass
    def json(self): return self.data

class FakeClient:
    responses = {}
    def __init__(self, *args, **kwargs): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass
    async def get(self, url): return FakeResponse(self.responses[url])

def test_health_requires_loaded_adapters():
    import asyncio
    FakeClient.responses = {system_status.S2_OPENAPI_URL:{"ready":True,"adapter":"v3"},
        system_status.S3_OPENAPI_URL:{"ready":True,"adapter":"qwen"}}
    with patch.object(system_status.httpx, "AsyncClient", FakeClient):
        status = asyncio.run(system_status.collect_service_status(True))
    assert set(status.values()) == {"up"}
    FakeClient.responses[system_status.S2_OPENAPI_URL] = {"ready":False}
    with patch.object(system_status.httpx, "AsyncClient", FakeClient):
        status = asyncio.run(system_status.collect_service_status(False))
    assert status["ocr"] == status["recall"] == "down"
