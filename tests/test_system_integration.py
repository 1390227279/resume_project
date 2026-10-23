"""Behavioral checks for production integration without loading models."""
import json
from unittest.mock import patch
import fitz
import pytest
from PIL import Image
from src.api.schemas import ParsedResumeSchema, TaskSubmitRequest
from src.api.model_contract import validate_ai_evaluation_output
from src.api.document_image import render_document

def evaluation():
    return {"overall_score":70, "radar_dimensions":{k:50 for k in
        ("technical","experience","education","communication","leadership","stability")},
        "pros":[], "cons":[], "advice":"Visible evidence only."}

@pytest.mark.parametrize("bad", [True, -1, 101, "75", 75.5, None])
def test_invalid_score_rejected(bad):
    value = evaluation(); value["overall_score"] = bad
    with pytest.raises(ValueError): validate_ai_evaluation_output(value)

def test_projects_and_display_contract():
    resume = ParsedResumeSchema(projects=[{"name":"Example", "keywords":["Python"]}])
    assert resume.model_dump()["projects"][0]["name"] == "Example"
    assert TaskSubmitRequest(jd_text="English JD").target_count == 5
    with pytest.raises(ValueError): TaskSubmitRequest(jd_text="JD", target_count=26)

def test_all_pdf_pages_rendered(tmp_path):
    source = tmp_path / "four.pdf"
    with fitz.open() as doc:
        for _ in range(4): doc.new_page(width=100, height=100)
        doc.save(source)
    target = tmp_path / "long.png"
    render_document(str(source), str(target))
    with Image.open(target) as image: assert image.size == (200,800)

def test_image_blocks_are_not_indexed_as_native_text(tmp_path):
    from scripts.accept_integrated import sample_pdfs
    from src.stage1_recall.extractor import PDFExtractor
    native, scan = sample_pdfs(tmp_path)
    extractor = PDFExtractor()
    assert "FastAPI" in extractor.extract_text(str(native))
    assert extractor.extract_text(str(scan)) == ""

def test_qwen_one_base_fallback_and_raw_recovery():
    from src.stage3_decision import decision_agent as agent
    req = agent.EvaluateRequest(jd_text="Engineer", parsed_resume=ParsedResumeSchema())
    with patch.object(agent, "generate_model_response", side_effect=["bad", json.dumps(evaluation())]) as generate:
        result = agent.evaluate_sync(req)
    assert result["scoring_source"] == "base_fallback"
    assert generate.call_args_list[1].kwargs["base"] is True
    req = agent.EvaluateRequest(jd_text="Engineer", resume_text="Resume visible text")
    with patch.object(agent, "generate_model_response", side_effect=["bad", json.dumps(evaluation())]) as generate:
        result = agent.evaluate_sync(req)
    assert result["extraction_source"] == "raw_text"
    assert "OCR resume text" in generate.call_args_list[1].args[0][1]["content"]

def test_control_cancellation_waits_for_current_thread():
    import asyncio
    import threading
    from src.api.inference_control import InferenceControl, controlled_inference
    control = InferenceControl()
    began, finish = threading.Event(), threading.Event()
    def inference():
        began.set()
        finish.wait(2)
        control.check("job")
    async def scenario():
        task = asyncio.create_task(controlled_inference(control,"job",inference))
        await asyncio.to_thread(began.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not control.done("job")
        finish.set()
        with pytest.raises(asyncio.CancelledError): await task
        assert control.done("job")
    asyncio.run(scenario())

def test_qwen_adapter_restores_after_generation_error():
    from contextlib import contextmanager
    from src.stage3_decision import decision_agent as agent
    import torch
    class Inputs(dict):
        @property
        def input_ids(self): return self["input_ids"]
        def to(self, device): return self
    class Tokenizer:
        eos_token_id = 1
        def apply_chat_template(self,*args,**kwargs): return "prompt"
        def __call__(self,*args,**kwargs): return Inputs(input_ids=torch.ones((1,3),dtype=torch.long))
    class Model:
        disabled = False
        @contextmanager
        def disable_adapter(self):
            self.disabled = True
            try: yield
            finally: self.disabled = False
        def generate(self,**kwargs):
            assert self.disabled
            raise RuntimeError("forced generation error")
    model = Model()
    with patch.object(agent.ModelEngine,"model",model), patch.object(agent.ModelEngine,"tokenizer",Tokenizer()), patch.object(agent.ModelEngine,"device","cpu"):
        with pytest.raises(RuntimeError): agent.generate_model_response([],base=True)
    assert not model.disabled
