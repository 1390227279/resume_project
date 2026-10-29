import json
from pathlib import Path
from unittest.mock import AsyncMock

import faiss
import numpy as np
import pytest

from src.stage1_recall import faiss_engine


def build(ids):
    engine = faiss_engine.FAISSEngine(dimension=2, use_gpu=False)
    vectors = np.asarray([[1., 0.], [0., 1.]][:len(ids)], dtype=np.float32)
    engine.build_index(vectors, ids)
    return engine


def test_metadata_only_snapshot_keeps_vectors_and_ids_together(tmp_path):
    path = str(tmp_path / "index.bin")
    engine = build(["RESUME_A.pdf", "RESUME_B.pdf"])
    engine.save_index(path)
    assert not Path(path).exists()
    assert json.loads(Path(path + ".meta.json").read_text())["version"] == 2
    restored = faiss_engine.FAISSEngine(dimension=2, use_gpu=False)
    restored.load_index(path)
    assert restored.doc_ids == ["RESUME_A.pdf", "RESUME_B.pdf"]
    assert restored.index.ntotal == 2
    assert restored.search(np.array([[0., 1.]], dtype=np.float32), 1)[0]["resume_id"] == "RESUME_B.pdf"


def test_failed_commit_preserves_previous_complete_snapshot(tmp_path, monkeypatch):
    path = str(tmp_path / "index.bin")
    engine = build(["RESUME_OLD.pdf"])
    engine.save_index(path)
    before = Path(path + ".meta.json").read_bytes()
    engine.build_index(np.array([[0., 1.]], dtype=np.float32), ["RESUME_NEW.pdf"])
    def reject(*args): raise OSError("commit interrupted")
    monkeypatch.setattr(faiss_engine.os, "replace", reject)
    with pytest.raises(OSError, match="interrupted"): engine.save_index(path)
    assert Path(path + ".meta.json").read_bytes() == before
    restored = faiss_engine.FAISSEngine(dimension=2, use_gpu=False)
    restored.load_index(path)
    assert restored.doc_ids == ["RESUME_OLD.pdf"]
    assert restored.index.ntotal == 1
    assert list(tmp_path.glob(".faiss_snapshot_*")) == []


def test_crash_after_commit_recovers_both_new_vectors_and_ids(tmp_path, monkeypatch):
    class Crash(BaseException): pass
    path = str(tmp_path / "index.bin")
    engine = build(["RESUME_OLD.pdf"])
    engine.save_index(path)
    engine.build_index(np.array([[0., 1.]], dtype=np.float32), ["RESUME_NEW.pdf"])
    replace = faiss_engine.os.replace
    def crash_after_replace(source, target):
        replace(source, target)
        raise Crash()
    monkeypatch.setattr(faiss_engine.os, "replace", crash_after_replace)
    with pytest.raises(Crash): engine.save_index(path)
    restored = faiss_engine.FAISSEngine(dimension=2, use_gpu=False)
    restored.load_index(path)
    assert restored.doc_ids == ["RESUME_OLD.pdf", "RESUME_NEW.pdf"]
    assert restored.index.ntotal == 2
    assert restored.search(np.array([[0., 1.]], dtype=np.float32), 1)[0]["resume_id"] == "RESUME_NEW.pdf"


def test_legacy_pair_loads_and_upgrade_does_not_overwrite_binary(tmp_path):
    path = str(tmp_path / "index.bin")
    original = build(["RESUME_LEGACY.pdf"])
    faiss.write_index(original.index, path)
    before = Path(path).read_bytes()
    Path(path + ".meta.json").write_text(json.dumps({"version": 1, "dimension": 2, "doc_ids": ["RESUME_LEGACY.pdf"]}))
    restored = faiss_engine.FAISSEngine(dimension=2, use_gpu=False)
    restored.load_index(path)
    assert restored.doc_ids == ["RESUME_LEGACY.pdf"]
    restored.build_index(np.array([[0., 1.]], dtype=np.float32), ["RESUME_ADDED.pdf"])
    restored.save_index(path)
    assert Path(path).read_bytes() == before
    final = faiss_engine.FAISSEngine(dimension=2, use_gpu=False)
    final.load_index(path)
    assert final.doc_ids == ["RESUME_LEGACY.pdf", "RESUME_ADDED.pdf"]


@pytest.fixture
def anyio_backend(): return "asyncio"


@pytest.mark.anyio
async def test_corrupt_snapshot_stops_gateway_startup(tmp_path, monkeypatch):
    from test_gateway_contract import gateway
    path = tmp_path / "index.bin"
    path.with_suffix(".bin.meta.json").write_text("corrupt")
    monkeypatch.setattr(gateway, "FAISS_INDEX_PATH", str(path))
    monkeypatch.setattr(gateway, "_restore_runtime_state", lambda: None)
    monkeypatch.setattr(gateway, "_restore_session_state", lambda: None)
    monkeypatch.setattr(gateway, "PDFExtractor", lambda: object())
    monkeypatch.setattr(gateway, "ResumeVectorizer", lambda: object())
    monkeypatch.setattr(gateway, "FAISSEngine", lambda **kwargs: faiss_engine.FAISSEngine(2, use_gpu=False))
    old_engines = (gateway.S1Engine.extractor, gateway.S1Engine.vectorizer, gateway.S1Engine.faiss_engine)
    try:
        with pytest.raises(RuntimeError, match="恢复失败"):
            async with gateway.lifespan(gateway.app):
                pytest.fail("corrupt persisted recall must never become a healthy empty pool")
    finally:
        gateway.S1Engine.extractor, gateway.S1Engine.vectorizer, gateway.S1Engine.faiss_engine = old_engines


def test_gateway_detects_metadata_only_snapshot(tmp_path, monkeypatch):
    from test_gateway_contract import gateway
    path = tmp_path / "index.bin"
    monkeypatch.setattr(gateway, "FAISS_INDEX_PATH", str(path))
    assert gateway.recall_snapshot_exists() is False
    Path(str(path) + ".meta.json").write_text("snapshot marker")
    assert gateway.recall_snapshot_exists() is True


@pytest.mark.anyio
async def test_gateway_starts_with_valid_metadata_only_index(tmp_path, monkeypatch):
    from test_gateway_contract import gateway, make_request, response_body
    path = str(tmp_path / "index.bin")
    build(["RESUME_A.pdf"]).save_index(path)
    monkeypatch.setattr(gateway, "FAISS_INDEX_PATH", path)
    monkeypatch.setattr(gateway, "OCR_BYPASS_PATH", str(tmp_path / "missing-bypass.json"))
    monkeypatch.setattr(gateway, "SOURCE_FILENAME_MAP_PATH", str(tmp_path / "missing-names.json"))
    monkeypatch.setattr(gateway, "_restore_runtime_state", lambda: None)
    monkeypatch.setattr(gateway, "_restore_session_state", lambda: None)
    monkeypatch.setattr(gateway, "_reconcile_resume_hashes", lambda ids: None)
    monkeypatch.setattr(gateway, "persist_session_state", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "persist_runtime_state", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "ACTIVE_SESSIONS", {})
    monkeypatch.setattr(gateway, "RESUME_SESSION_OWNERS", {})
    monkeypatch.setattr(gateway, "ACTIVE_PIPELINE_TASKS", {})
    monkeypatch.setattr(gateway, "OCR_BYPASS_RESUME_IDS", set())
    monkeypatch.setattr(gateway, "RESUME_SOURCE_FILENAMES", {})
    monkeypatch.setattr(gateway, "PDFExtractor", lambda: object())
    monkeypatch.setattr(gateway, "ResumeVectorizer", lambda: object())
    monkeypatch.setattr(gateway, "FAISSEngine", lambda **kwargs: faiss_engine.FAISSEngine(2, use_gpu=False))
    monkeypatch.setattr(gateway, "collect_service_status", AsyncMock(return_value={
        "gateway": "up", "recall": "up", "ocr": "up", "decision": "up"}))
    old = (gateway.S1Engine.extractor, gateway.S1Engine.vectorizer, gateway.S1Engine.faiss_engine)
    try:
        async with gateway.lifespan(gateway.app):
            assert gateway.S1Engine.faiss_engine.doc_ids == ["RESUME_A.pdf"]
            health = await gateway.get_system_health(make_request("/health"))
            assert health.status_code == 200
            assert response_body(health)["data"]["services"]["recall"] == "up"
    finally:
        gateway.S1Engine.extractor, gateway.S1Engine.vectorizer, gateway.S1Engine.faiss_engine = old
