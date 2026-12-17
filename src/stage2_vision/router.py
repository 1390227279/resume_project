"""Frozen V3 extraction with complete-document image input."""
import os, sys, asyncio, tempfile, threading
from pathlib import Path
from contextlib import asynccontextmanager, nullcontext
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training/tasks/resume_jd_scoring/scripts"))
from run_v3_complete_extraction import recover_resume, SHORT_PROMPT, TEXT_PROMPT
from evaluate_baseline import load_config, install_generation_guard
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.api.inference_control import InferenceControl, controlled_inference
from src.api.model_contract import has_resume_facts

ADAPTER = os.getenv("RESUME_OCR_ADAPTER", str(ROOT / "training/tasks/resume_json_extraction/outputs/v3_final/extraction_v3_3000_replay_v1_20260830_122017/checkpoint-epoch-2"))
CONFIG = ROOT / "training/tasks/resume_json_extraction/configs/task_v3_3000_final.yaml"
ENGINE = {}
LOCK = threading.Lock()
CONTROL = InferenceControl()

@asynccontextmanager
async def lifespan(app):
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer
    config = load_config(CONFIG)
    base_path = os.getenv("RESUME_OCR_BASE", config["baseline"]["base_model"])
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True, local_files_only=True)
    base = AutoModel.from_pretrained(base_path, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.float16, _attn_implementation="eager", use_safetensors=True).eval().to(os.getenv("RESUME_OCR_DEVICE", "cuda:0"))
    holder = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False).eval()
    model = holder.get_base_model()
    install_generation_guard(model, tokenizer, dict(config["baseline"]["generation"], json_completion_guard=False), torch)
    ENGINE.update(model=model, holder=holder, tokenizer=tokenizer, config=config, inference_requests=0)
    yield
    ENGINE.clear()
    torch.cuda.empty_cache()

app = FastAPI(title="DeepSeek OCR V3 LoRA", lifespan=lifespan)

class ExtractRequest(BaseModel):
    image_path: str
    job_id: str = ""

def extract_sync(path, job_id=""):
    import torch
    with LOCK, tempfile.TemporaryDirectory(prefix="resume-ocr-") as scratch:
        ENGINE["inference_requests"] += 1
        attempts = []
        for kind, prompt in (("v3", ENGINE["config"]["prompt"]), ("short_retry", SHORT_PROMPT), ("raw_text", TEXT_PROMPT)):
            CONTROL.check(job_id)
            with (ENGINE["holder"].disable_adapter() if kind == "raw_text" else nullcontext()), torch.inference_mode():
                output = str(ENGINE["model"].infer(ENGINE["tokenizer"], prompt=f"<image>\n{prompt}",
                    image_file=path, output_path=scratch, base_size=1024, image_size=640,
                    crop_mode=True, save_results=False, test_compress=False, eval_mode=True) or "")
            attempts.append(kind)
            if kind != "raw_text":
                resume, diagnostics = recover_resume(output)
                if resume is not None and has_resume_facts(resume):
                    return {"parsed_resume":resume, "raw_text":"", "extraction_source":kind,
                        "diagnostics":diagnostics, "attempts":attempts}
            elif output.strip():
                return {"parsed_resume":None, "raw_text":output, "extraction_source":"raw_text", "attempts":attempts}
        raise ValueError("EMPTY_OCR")

@app.get("/health")
async def health():
    return {"ready":bool(ENGINE), "adapter":ADAPTER, "inference_requests":ENGINE.get("inference_requests",0)}

@app.post("/v1/extract_resume")
async def extract_resume(req: ExtractRequest):
    if not os.path.isfile(req.image_path):
        raise HTTPException(404, "图片不存在")
    try:
        return {"code":200, "data":await controlled_inference(CONTROL, req.job_id, extract_sync, req.image_path, req.job_id)}
    except Exception as exc:
        raise HTTPException(500, "OCR处理失败") from exc

@app.post("/v1/cancel/{job_id}")
async def cancel(job_id: str):
    CONTROL.cancel(job_id)
    return {"done":CONTROL.done(job_id)}
