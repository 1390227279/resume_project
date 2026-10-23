#!/usr/bin/env python3
"""Run a small real integration acceptance when the selected GPU becomes idle.

Uses two disposable synthetic PDFs, no benchmark labels, no training. Stops only
the services started by this run, and writes one runtime acceptance report.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
import fitz
import httpx

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "run/integration_acceptance.json"
REFERENCE_IMAGE = ROOT / "data/synthetic_resume_v3_3000/data/images/synthetic_v3_00000.png"

def gpu_idle(index):
    uuid = subprocess.check_output(["nvidia-smi","-i",str(index),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True)
    return uuid not in apps.splitlines()

def sample_pdfs(directory):
    native, scan = directory / "native.pdf", directory / "scan.pdf"
    pages = [
        "INTEGRATION EXAMPLE\nBackend Engineer\n\nWORK EXPERIENCE\nExample Software Ltd | Backend Engineer\n2023-01 - 2025-12\nBuilt Python and FastAPI services and PostgreSQL APIs.\nImplemented automated tests and Docker deployments.\n\nPROJECTS\nIntegration API | 2024-01 - 2024-12\nBuilt a REST API with FastAPI and PostgreSQL.\nKeywords: Python, FastAPI, PostgreSQL",
        "EDUCATION\nExample University\nBSc Computer Science | 2019-09 - 2023-06\n\nSKILLS\nBackend: Python, FastAPI, PostgreSQL, Docker\nTesting: pytest, automated API testing\n\nCONTACT\nintegration.example@example.com",
    ]
    with fitz.open() as doc:
        for text in pages:
            page = doc.new_page(width=612,height=792)
            page.insert_text((54,65), text, fontsize=12)
        doc.save(native)
        with fitz.open() as image_doc:
            for page in doc:
                pix = page.get_pixmap(matrix=fitz.Matrix(2,2))
                image_page = image_doc.new_page(width=612,height=792)
                image_page.insert_image(image_page.rect,stream=pix.tobytes("png"))
            image_doc.save(scan, deflate=True)
    return native, scan

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",type=int,default=1)
    parser.add_argument("--wait-hours",type=float,default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_hours * 3600
    OUTPUT.parent.mkdir(exist_ok=True)
    while not gpu_idle(args.device):
        OUTPUT.write_text(json.dumps({"status":"waiting_for_idle_gpu","device":args.device}),encoding="utf-8")
        if time.monotonic() >= deadline:
            OUTPUT.write_text(json.dumps({"status":"blocked_gpu_busy","device":args.device}),encoding="utf-8")
            raise RuntimeError("Selected GPU is occupied; no models were started")
        time.sleep(60)
    report = {"status":"running", "device":args.device,
        "code_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    OUTPUT.write_text(json.dumps(report),encoding="utf-8")
    started = False
    session = None
    try:
        env = dict(os.environ,RESUME_GPU=str(args.device),RESUME_GATEWAY_HOST="127.0.0.1")
        subprocess.run(["bash","scripts/start_integrated.sh"],cwd=ROOT,env=env,check=True)
        started = True
        with httpx.Client(base_url="http://127.0.0.1:8000/api/v1",timeout=30) as client:
            def data(method,path,**kwargs):
                response = client.request(method,path,**kwargs)
                response.raise_for_status()
                return response.json()["data"]
            session = data("POST","/session")["session_id"]
            client.headers["X-Resume-Session-ID"] = session
            report["model_health"] = {name:httpx.get(f"http://127.0.0.1:{port}/health").json() for name,port in (("ocr",8002),("qwen",8001))}
            reference = httpx.post("http://127.0.0.1:8002/v1/extract_resume",json={
                "image_path":str(REFERENCE_IMAGE),"job_id":"acceptance-reference"},timeout=1200)
            reference.raise_for_status()
            reference_data = reference.json()["data"]
            assert reference_data.get("parsed_resume") is not None, "V3 reference image failed structured extraction"
            report["reference_extraction"] = reference_data
            with tempfile.TemporaryDirectory(prefix="resume-acceptance-") as directory:
                native, scan = sample_pdfs(Path(directory))
                with native.open("rb") as first, scan.open("rb") as second:
                    batch = data("POST","/database/upload",files=[("files",("native.pdf",first,"application/pdf")),("files",("scan.pdf",second,"application/pdf"))])
                assert batch["accepted_count"] == 2, batch
                for _ in range(120):
                    state = data("GET","/database/batch/" + batch["batch_id"])
                    if state["status"] in ("succeeded","failed"): break
                    time.sleep(1)
                assert state["succeeded"] == 2, state
                def score(jd,count):
                    task = data("POST","/task/submit",json={"jd_text":jd,"target_count":count})
                    for _ in range(1800):
                        state = data("GET","/task/" + task["task_id"])
                        if state["status"] in ("succeeded","failed","cancelled"): break
                        time.sleep(2)
                    assert state["status"] == "succeeded", state
                    return data("GET","/task/result/" + task["task_id"])
                first_result = score("Backend Engineer. Required: Python, FastAPI, PostgreSQL and automated API testing. Preferred: Docker deployment experience.",1)
                assert first_result["summary"]["survived_count"] == 2, first_result
                assert first_result["summary"]["text_recalled_count"] == 1, first_result
                assert first_result["summary"]["ocr_bypass_count"] == 1, first_result
                assert first_result["summary"]["scored_count"] == 2, first_result
                assert len(first_result["top_candidates"]) == 1, first_result
                for candidate in first_result["top_candidates"]:
                    assert "projects" in candidate["parsed_resume"], candidate
                data_url = "/resume/" + first_result["top_candidates"][0]["resume_id"] + "/pdf"
                assert client.get(data_url).content.startswith(b"%PDF")
                assert httpx.get("http://127.0.0.1:8000/api/v1" + data_url).status_code == 404
                count_before = httpx.get("http://127.0.0.1:8002/health").json()["inference_requests"]
                second_result = score("API Test Engineer. Required: Python and pytest testing of REST APIs. Preferred: FastAPI experience.",2)
                count_after = httpx.get("http://127.0.0.1:8002/health").json()["inference_requests"]
                assert count_after == count_before, "Changing JD unexpectedly reran OCR"
                report.update(first_result=first_result,second_result=second_result,ocr_cache_reuse=True,pdf_access_isolated=True)
                data("POST",f"/session/{session}/release")
                time.sleep(25)
                assert client.post(f"/session/{session}/heartbeat").status_code == 404
                report["session_cleanup"] = True
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        if session:
            try:
                httpx.post(f"http://127.0.0.1:8000/api/v1/session/{session}/release",timeout=10)
                time.sleep(25)
            except httpx.HTTPError:
                pass
        raise
    finally:
        if started:
            subprocess.run(["bash","scripts/stop_engines.sh"],cwd=ROOT,check=False)
        OUTPUT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__ == "__main__":
    run()
