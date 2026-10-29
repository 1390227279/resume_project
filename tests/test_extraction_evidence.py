"""Do not replace visible raw evidence with a schema-valid empty extraction."""
import json
from unittest.mock import patch

import pytest

from src.api.model_contract import has_resume_facts, normalize_s2_output
from src.api.schemas import ParsedResumeSchema
from src.stage3_decision import decision_agent as agent
from src.api.services import ocr_client


def evaluation():
    return {"overall_score": 70, "radar_dimensions": dict.fromkeys(
        ("technical", "experience", "education", "communication", "leadership", "stability"), 50),
        "pros": ["Python evidence"], "cons": [], "advice": "Review experience."}


@pytest.mark.parametrize("value", [
    [],
    {},
    {"parsed_resume": {}},
    {"basics": {}, "work": []},
    ParsedResumeSchema().model_dump(),
    {"basics": {}, "work": [{}], "education": [], "projects": [], "skills": [{"keywords": [" "]}]},
])
def test_empty_direct_json_does_not_count_as_extraction(value):
    assert normalize_s2_output(value, require_facts=True).parsed_resume is None
    assert normalize_s2_output(json.dumps(value), require_facts=True).parsed_resume is None
    assert normalize_s2_output(value, require_facts=True).raw_text == ""
    assert normalize_s2_output(json.dumps(value), require_facts=True).raw_text == ""


def test_minimal_real_fact_remains_usable():
    value = ParsedResumeSchema(skills=[{"keywords": ["Python"]}]).model_dump()
    assert has_resume_facts(value)
    assert normalize_s2_output(value, require_facts=True).parsed_resume["skills"][0]["keywords"] == ["Python"]


def test_empty_base_recovery_keeps_original_text_and_source():
    original = "Developed Python APIs for seven years at Example Company."
    req = agent.EvaluateRequest(jd_text="Python developer", resume_text=original)
    with patch.object(agent, "generate_model_response", side_effect=[
        json.dumps(ParsedResumeSchema().model_dump()), json.dumps(evaluation())
    ]) as generate:
        result = agent.evaluate_sync(req)
    scoring_prompt = generate.call_args_list[1].args[0][1]["content"]
    assert original in scoring_prompt
    assert "OCR resume text" in scoring_prompt
    assert result["extraction_source"] == "raw_text"
    assert result["scoring_source"] == "lora"
    assert result["ai_evaluation"]["overall_score"] == 70
    assert result["parsed_resume"] == ParsedResumeSchema().model_dump()


def test_nonempty_base_recovery_uses_structured_facts():
    value = ParsedResumeSchema(basics={"name": "Example Candidate"}).model_dump()
    req = agent.EvaluateRequest(jd_text="Python developer", resume_text="visible original")
    with patch.object(agent, "generate_model_response", side_effect=[json.dumps(value), json.dumps(evaluation())]) as generate:
        result = agent.evaluate_sync(req)
    assert "Structured resume JSON:" in generate.call_args_list[1].args[0][1]["content"]
    assert result["parsed_resume"]["basics"]["name"] == "Example Candidate"
    assert result["extraction_source"] == "base_json_recovery"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_production_vision_client_rejects_empty_details_and_keeps_raw(monkeypatch):
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {"code": 200, "data": {
                "parsed_resume": ParsedResumeSchema().model_dump(),
                "raw_text": "Visible Python experience", "extraction_source": "raw_text"}}
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): return Response()
    monkeypatch.setattr(ocr_client.AIModelClient, "_pending_inference", {})
    monkeypatch.setattr(ocr_client.httpx, "AsyncClient", Client)
    result = await ocr_client.AIModelClient.call_vision_service("model-free.png")
    assert result.parsed_resume is None
    assert result.parse_source == "qwen_fallback"
    assert result.raw_text == "Visible Python experience"


@pytest.mark.anyio
@pytest.mark.parametrize("value", [
    ParsedResumeSchema().model_dump(), {}, {"parsed_resume": {}}, {"basics": {}, "work": []}, "{}", []
])
async def test_fact_free_vision_without_raw_is_explicit_failure(monkeypatch, value):
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"code": 200, "data": value}
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): return Response()
    monkeypatch.setattr(ocr_client.AIModelClient, "_pending_inference", {})
    monkeypatch.setattr(ocr_client.httpx, "AsyncClient", Client)
    with pytest.raises(ocr_client.AIModelServiceError) as raised:
        await ocr_client.AIModelClient.call_vision_service("model-free.png")
    assert raised.value.error_type == "MODEL_INVALID_RESPONSE"
    assert raised.value.retryable is False


@pytest.mark.anyio
async def test_raw_only_scoring_placeholder_is_not_rejected(monkeypatch):
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {"code": 200, "data": {
                "ai_evaluation": evaluation(), "parsed_resume": ParsedResumeSchema().model_dump(),
                "extraction_source": "raw_text", "scoring_source": "lora"}}
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): return Response()
    monkeypatch.setattr(ocr_client.AIModelClient, "_pending_inference", {})
    monkeypatch.setattr(ocr_client.httpx, "AsyncClient", Client)
    result = await ocr_client.AIModelClient.call_decision_service("JD", "visible raw text")
    assert result["extraction_source"] == "raw_text"
    assert result["parsed_resume"] == ParsedResumeSchema().model_dump()
    assert result["ai_evaluation"]["overall_score"] == 70


def test_ocr_empty_json_attempts_continue_to_raw_text(monkeypatch):
    from src.stage2_vision import router
    from contextlib import nullcontext
    outputs = iter(["empty-first", "empty-short", "Visible raw Python experience"])
    class Model:
        def infer(self, *args, **kwargs): return next(outputs)
    class Holder:
        def disable_adapter(self): return nullcontext()
    monkeypatch.setattr(router, "ENGINE", {"model": Model(), "holder": Holder(), "tokenizer": object(),
        "config": {"prompt": "unchanged"}, "inference_requests": 0})
    monkeypatch.setattr(router, "recover_resume", lambda text: (ParsedResumeSchema().model_dump(), {}))
    result = router.extract_sync("model-free.png", "test-empty-json")
    assert result["parsed_resume"] is None
    assert result["raw_text"] == "Visible raw Python experience"
    assert result["extraction_source"] == "raw_text"
    assert result["attempts"] == ["v3", "short_retry", "raw_text"]
