import json
import pytest
from src.stage3_decision.decision_agent import EvaluateRequest, build_evaluation_prompts, parse_model_response, SYSTEM_PROMPT

def test_prompts_match_frozen_english_contract():
    req = EvaluateRequest(jd_text="Python Engineer", parsed_resume={})
    system, user = build_evaluation_prompts(req)
    assert system == SYSTEM_PROMPT
    assert user.startswith("Job description:\nPython Engineer\n\nStructured resume JSON:\n")
    assert '"projects":[]' in user
    raw = EvaluateRequest(jd_text="Engineer", resume_text="Visible OCR facts")
    assert "may contain recognition noise" in build_evaluation_prompts(raw)[1]

def test_incomplete_scoring_is_rejected_not_filled_with_zero():
    with pytest.raises(ValueError):
        parse_model_response(json.dumps({"overall_score":80,"radar_dimensions":{"technical":85}}))

def test_request_requires_content():
    with pytest.raises(ValueError): EvaluateRequest(jd_text="JD")
