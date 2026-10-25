"""Contract outcomes for mixed uploads; no GPU/model is loaded."""
import asyncio
import hashlib
import io
import json
import os
import stat
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fitz
import httpx
import pytest
from PIL import Image
from fastapi import BackgroundTasks, HTTPException, UploadFile
from starlette.datastructures import Headers

from test_gateway_contract import gateway, make_request, response_body, TEST_SESSION_ID
from src.api import upload_v2
from src.api.document_image import render_document
from src.api.ocr_bypass_store import load_ocr_bypass_ids
from src.api.resume_hash_store import load_resume_hashes
from src.api.session_store import load_session_state


@pytest.fixture
def anyio_backend():
    return "asyncio"


def pdf(text="Python FastAPI engineer with automated testing experience"):
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), text)
        return doc.tobytes()


def image(format="PNG", color="white"):
    stream = io.BytesIO()
    Image.new("RGB", (32, 60), color).save(stream, format=format)
    return stream.getvalue()


def archive(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name, data in entries:
            output.writestr(name, data)
    return stream.getvalue()


def upload(name, data, mime="application/octet-stream"):
    return UploadFile(io.BytesIO(data), filename=name, headers=Headers({"content-type": mime}))


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    for name in ("ACTIVE_TASKS", "ACTIVE_BATCHES", "ACTIVE_PIPELINE_TASKS", "ACTIVE_SESSIONS",
                 "RESUME_SOURCE_FILENAMES", "RESUME_FILE_HASHES", "RESUME_SESSION_OWNERS",
                 "PENDING_UPLOAD_HASHES", "EXTRACTION_CACHE"):
        monkeypatch.setattr(gateway, name, {})
    monkeypatch.setattr(gateway, "OCR_BYPASS_RESUME_IDS", set())
    monkeypatch.setattr(gateway, "S1_ENGINE_LOCK", asyncio.Lock())
    gateway.ACTIVE_SESSIONS[TEST_SESSION_ID] = {"last_seen": 1, "cleanup_after": None}
    monkeypatch.setattr(gateway, "RAW_RESUME_DIR", str(tmp_path))
    monkeypatch.setattr(gateway, "persist_runtime_state", lambda **kwargs: None)
    for name, filename in (("OCR_BYPASS_PATH", "bypass.json"), ("RESUME_HASH_PATH", "hashes.json"),
                           ("SOURCE_FILENAME_MAP_PATH", "names.json"), ("SESSION_STATE_PATH", "session.json")):
        monkeypatch.setattr(gateway, name, str(tmp_path / filename))
    def native(path):
        with fitz.open(path) as doc:
            return " ".join(page.get_text() for page in doc)
    class Index:
        doc_ids = []
        def __init__(self): self.doc_ids = []
        def build_index(self, vectors, ids): self.doc_ids.extend(ids)
        def remove_documents(self, ids): self.doc_ids = [rid for rid in self.doc_ids if rid not in ids]
    monkeypatch.setattr(gateway.S1Engine, "extractor", SimpleNamespace(extract_text=native))
    monkeypatch.setattr(gateway.S1Engine, "vectorizer", SimpleNamespace(encode_resumes=lambda texts, ids: ([], ids)))
    monkeypatch.setattr(gateway.S1Engine, "faiss_engine", Index())
    return tmp_path


async def submit(files):
    background = BackgroundTasks()
    response = await gateway.upload_database(make_request("/api/v1/database/upload"), background, files)
    assert response.status_code == 202, response.body
    body = response_body(response)["data"]
    assert body["acceptance_pending"] is True
    assert body["accepted_count"] == 0
    before = gateway.ACTIVE_BATCHES[body["batch_id"]]
    assert before["total_is_final"] is False
    await background()
    return body["batch_id"], gateway.ACTIVE_BATCHES[body["batch_id"]]


@pytest.mark.anyio
async def test_mixed_batch_partial_rejection_names_metadata_and_cleanup(isolated):
    original = pdf()
    files = [upload("direct.pdf", original), upload("people.zip", archive([
        ("a/Alex.pdf", pdf("Engineer one with Python and API testing experience")),
        ("b/Alex.pdf", pdf("Engineer two with PostgreSQL and deployment experience")),
        ("scan.png", image()), ("copy.pdf", original), ("notes.txt", b"notes"),
        ("broken.png", b"broken"), ("nested.zip", archive([])),
        ("__MACOSX/._scan.png", b"metadata")]))]
    batch_id, batch = await submit(files)
    assert batch["status"] == "succeeded"
    assert batch["phase"] == "completed" and batch["total_is_final"]
    assert (batch["total"], batch["succeeded"], batch["failed"], batch["bypassed"]) == (4, 4, 0, 1)
    assert (batch["rejected_count"], batch["duplicate_count"], batch["ignored_count"]) == (3, 1, 1)
    assert batch["discovered_count"] == 8
    assert len({i["item_id"] for i in batch["items"]}) == 8
    alex = [i for i in batch["items"] if i["source_filename"] == "Alex.pdf"]
    assert len(alex) == 2 and alex[0]["resume_id"] != alex[1]["resume_id"]
    assert {i["source_relative_path"] for i in alex} == {"a/Alex.pdf", "b/Alex.pdf"}
    actual = response_body(await gateway.get_batch_status(batch_id, make_request("/batch")))["data"]
    assert actual["items"] == batch["items"]
    assert actual["archive_results"][0]["status"] == "succeeded"
    listed = response_body(await gateway.list_database_resumes(make_request("/resumes")))["data"]["resumes"]
    assert len(listed) == 4
    assert {r["media_type"] for r in listed} == {"image/png", "application/pdf"}
    assert not list(isolated.glob(".upload-*"))
    # Source metadata + image ownership survive the existing persistence path.
    gateway.persist_session_state()
    _, owners = load_session_state(gateway.SESSION_STATE_PATH)
    rid = next(i["resume_id"] for i in batch["items"] if i["source_filename"] == "scan.png")
    assert owners[rid] == TEST_SESSION_ID
    assert rid in load_ocr_bypass_ids(gateway.OCR_BYPASS_PATH, str(isolated))
    assert rid in load_resume_hashes(gateway.RESUME_HASH_PATH, str(isolated), [rid])
    assert upload_v2.metadata(gateway, rid)["source_archive"] == "people.zip"
    response = await gateway.view_original_document(rid, make_request("/original"))
    assert response.media_type == "image/png" and response.headers["cache-control"] == "no-store"
    assert Path(response.path).read_bytes() == image()
    with pytest.raises(HTTPException): await gateway.view_original_pdf(rid, make_request("/pdf"))
    with pytest.raises(HTTPException): await gateway.view_original_document(rid, make_request("/original", ""))
    assert await gateway.cleanup_session(TEST_SESSION_ID)
    assert not list(isolated.glob("RESUME_*"))


@pytest.mark.anyio
async def test_duplicate_only_reuses_current_session_not_other_session(isolated):
    content = image()
    _, first = await submit([upload("first.png", content)])
    rid = first["items"][0]["resume_id"]
    _, second = await submit([upload("second.png", content)])
    assert second["status"] == "succeeded"
    assert second["accepted_count"] == 0 and second["duplicate_count"] == 1
    assert second["duplicates"][0]["duplicate_of_resume_id"] == rid
    gateway.RESUME_SESSION_OWNERS[rid] = "OTHER"
    _, third = await submit([upload("third.png", content)])
    assert third["succeeded"] == 1 and third["duplicate_count"] == 0


@pytest.mark.anyio
async def test_limit_after_unwrap_and_dedup(isolated, monkeypatch):
    monkeypatch.setattr(gateway, "MAX_FILES_PER_BATCH", 2)
    white, black = image(), image(color="black")
    _, batch = await submit([upload("a.png", white), upload("all.zip", archive([
        ("a-copy.png", white), ("b.png", black), ("c.png", image(color="red"))]))])
    assert (batch["accepted_count"], batch["duplicate_count"], batch["rejected_count"]) == (2, 1, 1)
    assert batch["rejected"][0]["reason"] == "TOO_MANY_FILES"


@pytest.mark.anyio
@pytest.mark.parametrize("bad_name", ["../escape.pdf", "/root/a.pdf", "D:/a.pdf", "..\\a.pdf"])
async def test_unsafe_archive_rolls_back_whole_pack_not_good_neighbor(isolated, bad_name):
    _, batch = await submit([upload("safe.png", image()), upload("bad.zip", archive([
        ("safe.pdf", pdf()), (bad_name, pdf())]))])
    assert batch["succeeded"] == 1
    assert len(batch["items"]) == 1
    assert batch["archive_results"][0]["reason"] == "UNSAFE_ARCHIVE_PATH"
    assert len(list(isolated.glob("RESUME_*"))) == 1


@pytest.mark.anyio
async def test_symlink_and_corrupt_and_empty_archives(isolated):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        entry = zipfile.ZipInfo("link.pdf"); entry.create_system = 3
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(entry, "../target")
    _, batch = await submit([upload("link.zip", stream.getvalue()), upload("corrupt.zip", b"not zip"),
                              upload("empty.zip", archive([]))])
    assert batch["status"] == "failed"
    assert {a["reason"] for a in batch["archive_results"]} == {"UNSAFE_ARCHIVE_PATH", "INVALID_ARCHIVE", "EMPTY_ARCHIVE"}
    assert not list(isolated.glob("RESUME_*"))


@pytest.mark.anyio
async def test_inflated_budget_all_or_none(isolated, monkeypatch):
    cfg = replace(upload_v2.Limits.configured(gateway), unpacked_bytes=100)
    monkeypatch.setattr(upload_v2.Limits, "configured", classmethod(lambda cls, g: cfg))
    _, batch = await submit([upload("bomb.zip", archive([("a.txt", b"x" * 101)])), upload("ok.png", image())])
    assert batch["archive_results"][0]["reason"] == "ARCHIVE_LIMIT_EXCEEDED"
    assert batch["succeeded"] == 1


@pytest.mark.anyio
async def test_encrypted_archive_is_rejected(isolated):
    data = bytearray(archive([("resume.pdf", pdf())]))
    # Set the ZIP encryption bits in both headers; no external zip utility required.
    offset = data.index(b"PK\x03\x04"); data[offset + 6] |= 1
    offset = data.index(b"PK\x01\x02"); data[offset + 8] |= 1
    _, batch = await submit([upload("encrypted.zip", bytes(data))])
    assert batch["status"] == "failed"
    assert batch["archive_results"][0]["reason"] == "ENCRYPTED_ARCHIVE_UNSUPPORTED"
    assert not list(isolated.glob("RESUME_*"))


@pytest.mark.anyio
async def test_session_close_before_worker_stops_and_cleans_staging(isolated):
    background = BackgroundTasks()
    response = await gateway.upload_database(make_request("/upload"), background,
                                              [upload("resume.png", image())])
    batch_id = response_body(response)["data"]["batch_id"]
    assert not await gateway.cleanup_session(TEST_SESSION_ID)
    await background()
    assert gateway.ACTIVE_BATCHES[batch_id]["status"] == "failed"
    assert not list(isolated.glob("RESUME_*"))
    assert not list(isolated.glob(".upload-*"))
    assert await gateway.cleanup_session(TEST_SESSION_ID)


@pytest.mark.anyio
async def test_cancel_waiting_batch_does_not_leave_running_state(isolated):
    background = BackgroundTasks()
    response = await gateway.upload_database(make_request("/upload"), background,
                                              [upload("resume.png", image())])
    batch_id = response_body(response)["data"]["batch_id"]
    await gateway.S1_ENGINE_LOCK.acquire()
    task = asyncio.create_task(background())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    gateway.S1_ENGINE_LOCK.release()
    assert gateway.ACTIVE_BATCHES[batch_id]["status"] == "failed"
    assert not list(isolated.glob(".upload-*"))


def test_staging_cleanup_does_not_remove_unrelated_paths(isolated):
    kept = isolated / "keep"; kept.mkdir()
    upload_v2.cleanup_staging(gateway, {"_staging_name": str(kept)})
    upload_v2.cleanup_staging(gateway, {"_staging_name": "../.upload-other"})
    assert kept.exists()


@pytest.mark.anyio
async def test_partial_index_failure_does_not_lose_image(isolated, monkeypatch):
    monkeypatch.setattr(gateway.S1Engine.vectorizer, "encode_resumes", lambda *args: (_ for _ in ()).throw(ValueError()))
    _, batch = await submit([upload("a.pdf", pdf()), upload("b.png", image())])
    assert batch["status"] == "succeeded"
    assert (batch["processed"], batch["succeeded"], batch["failed"]) == (2, 1, 1)
    assert [i["status"] for i in batch["items"]] == ["failed", "succeeded"]
    assert batch["errors"][0]["item_id"] == batch["items"][0]["item_id"]
    assert len(list(isolated.glob("RESUME_*"))) == 1


@pytest.mark.parametrize("format,suffix", [("JPEG", ".jpg"), ("PNG", ".png"), ("WEBP", ".webp"), ("BMP", ".bmp"), ("TIFF", ".tiff")])
def test_image_format_validation_and_render(isolated, format, suffix):
    source = isolated / ("source" + suffix); source.write_bytes(image(format))
    upload_v2.check_document(source, suffix, upload_v2.Limits())
    target = isolated / "render.png"
    render_document(str(source), str(target))
    with Image.open(target) as rendered: assert rendered.size == (32, 60) and rendered.mode == "RGB"


@pytest.mark.anyio
async def test_pdf_limits_rejected_before_indexing_in_direct_and_archive_uploads(isolated, monkeypatch):
    with fitz.open() as doc:
        for _ in range(13):
            doc.new_page(width=100, height=100)
        over_pages = doc.tobytes()
    with fitz.open() as doc:
        doc.new_page(width=4000, height=4000)
        over_pixels = doc.tobytes()
    _, batch = await submit([upload("many.pdf", over_pages),
        upload("large.zip", archive([("huge.pdf", over_pixels)])), upload("valid.pdf", pdf())])
    assert batch["succeeded"] == 1
    assert batch["rejected_count"] == 2
    assert {item["reason"] for item in batch["rejected"]} == {
        "PDF_PAGE_LIMIT_EXCEEDED", "PDF_IMAGE_TOO_LARGE"}
    assert len(gateway.S1Engine.faiss_engine.doc_ids) == 1


def test_pdf_admission_and_render_share_configured_limits(isolated, monkeypatch):
    monkeypatch.setenv("RESUME_PDF_MAX_PAGES", "2")
    monkeypatch.setenv("RESUME_PDF_MAX_PIXELS", "80000")
    source, target = isolated / "two.pdf", isolated / "render.png"
    with fitz.open() as doc:
        for _ in range(2):
            doc.new_page(width=100, height=100)
        doc.save(source)
    upload_v2.check_document(source, ".pdf", upload_v2.Limits())
    render_document(str(source), str(target))
    with Image.open(target) as rendered:
        assert rendered.size == (200, 400)
    monkeypatch.setenv("RESUME_PDF_MAX_PIXELS", "79999")
    with pytest.raises(upload_v2.UploadValidationError, match="PDF_IMAGE_TOO_LARGE"):
        upload_v2.check_document(source, ".pdf", upload_v2.Limits())
    with pytest.raises(ValueError, match="PDF长图尺寸超限"):
        render_document(str(source), str(target))


def test_image_render_uses_configured_file_limit(isolated, monkeypatch):
    monkeypatch.setenv("RESUME_MAX_FILE_SIZE_MB", "20")
    source, target = isolated / "large.bmp", isolated / "render.png"
    Image.new("RGB", (2000, 2000), "white").save(source)
    assert source.stat().st_size > 10 * upload_v2.CHUNK
    upload_v2.check_document(source, ".bmp", replace(upload_v2.Limits(), file_bytes=20 * upload_v2.CHUNK))
    render_document(str(source), str(target))
    with Image.open(target) as rendered:
        assert rendered.size == (2000, 2000)
    monkeypatch.setenv("RESUME_MAX_FILE_SIZE_MB", "10")
    # The gateway fixture deliberately isolates imports; assert the public reason,
    # not exception identity across two isolated module instances.
    with pytest.raises(ValueError, match="FILE_TOO_LARGE") as error:
        render_document(str(source), str(target))
    assert error.value.reason == "FILE_TOO_LARGE"


def test_reject_multi_frame_and_wrong_signature(isolated):
    source = isolated / "multi.tiff"
    Image.new("RGB", (10, 10)).save(source, save_all=True, append_images=[Image.new("RGB", (10, 10))])
    with pytest.raises(upload_v2.UploadValidationError, match="MULTIFRAME_IMAGE_UNSUPPORTED"):
        upload_v2.check_document(source, ".tiff", upload_v2.Limits())
    source.write_bytes(image())
    with pytest.raises(upload_v2.UploadValidationError, match="INVALID_IMAGE_FILE"):
        upload_v2.check_document(source, ".jpg", upload_v2.Limits())
    with pytest.raises(upload_v2.UploadValidationError, match="IMAGE_TOO_LARGE"):
        upload_v2.check_document(source, ".png", replace(upload_v2.Limits(), pixels=10))


@pytest.mark.anyio
async def test_real_multipart_route_and_request_limit(isolated, monkeypatch):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://test") as client:
        response = await client.post("/api/v1/database/upload", headers={"X-Resume-Session-ID": TEST_SESSION_ID},
                                     files=[("files", ("resume.png", image(), "image/png"))])
        assert response.status_code == 202
        result = await client.get("/api/v1/database/batch/" + response.json()["data"]["batch_id"],
                                  headers={"X-Resume-Session-ID": TEST_SESSION_ID})
        assert result.json()["data"]["bypassed"] == 1
        monkeypatch.setenv("RESUME_MAX_UPLOAD_REQUEST_MB", "1")
        response = await client.post("/api/v1/database/upload", content=b"a" * (1024 * 1024 + 1))
        assert response.status_code == 413
        async def chunks():
            yield b'--test\r\nContent-Disposition: form-data; name="files"; filename="large.png"\r\nContent-Type: image/png\r\n\r\n'
            yield b"a" * (1024 * 1024)
            yield b'\r\n--test--\r\n'
        response = await client.post("/api/v1/database/upload", headers={"content-type":"multipart/form-data; boundary=test"}, content=chunks())
        assert response.status_code == 413
