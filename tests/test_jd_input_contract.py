from unittest.mock import AsyncMock, Mock, patch

import httpx
import numpy as np
import pytest

from src.api.input_limits import MAX_JD_UTF8_BYTES, ModelInputTooLongError
from src.api.schemas import ParsedResumeSchema, TaskSubmitRequest
from src.api.services import ocr_client
from src.api.candidate_processing import build_candidate_failure
from src.stage3_decision import decision_agent as agent


@pytest.mark.parametrize("factory", [TaskSubmitRequest, agent.EvaluateRequest])
def test_jd_limit_is_shared_and_never_truncates(factory):
    kwargs = {"resume_text": "visible facts"} if factory is agent.EvaluateRequest else {}
    accepted = "x" * MAX_JD_UTF8_BYTES
    assert factory(jd_text=" " + accepted + " ", **kwargs).jd_text == accepted
    with pytest.raises(ValueError, match="UTF-8"):
        factory(jd_text=accepted + "x", **kwargs)
    with pytest.raises(ValueError, match="UTF-8"):
        factory(jd_text="界" * (MAX_JD_UTF8_BYTES // 3 + 1), **kwargs)


def test_long_jd_query_uses_tail_and_short_query_is_unchanged():
    from src.stage1_recall.vectorizer import ResumeVectorizer
    class Tokenizer:
        def encode(self, text, **kwargs): return list(text)
        def decode(self, tokens, **kwargs): return "".join(tokens)
        def num_special_tokens_to_add(self, **kwargs): return 2
    class Model:
        max_seq_length = 6
        tokenizer = Tokenizer()
        seen = []
        def encode(self, texts, **kwargs):
            self.seen = list(texts)
            return np.asarray([[1., 0.] if text[0] == "A" else [0., 1.] for text in texts], dtype=np.float32)
    vectorizer = ResumeVectorizer.__new__(ResumeVectorizer)
    vectorizer.device = "cpu"
    vectorizer.model = Model()
    result = vectorizer.encode(["ABCDEFGH"]).numpy()
    assert "".join(vectorizer.model.seen) == "ABCDEFGH"
    assert all(len(chunk) <= 4 for chunk in vectorizer.model.seen)
    np.testing.assert_allclose(result, [[2 ** -0.5, 2 ** -0.5]], atol=1e-6)
    short = vectorizer.encode(["ABC"]).numpy()
    assert vectorizer.model.seen == ["ABC"]
    np.testing.assert_array_equal(short, [[1., 0.]])


def test_query_windows_keep_original_text_without_wordpiece_roundtrip():
    from src.stage1_recall.vectorizer import ResumeVectorizer
    class Tokenizer:
        def encode(self, text, **kwargs): return list(text)
        def decode(self, tokens, **kwargs): return "##" + "".join(tokens)
        def num_special_tokens_to_add(self, **kwargs): return 2
    class Model:
        max_seq_length = 6
        tokenizer = Tokenizer()
        seen = []
        def encode(self, texts, **kwargs):
            self.seen = list(texts)
            return np.tile(np.asarray([[1., 0.]], dtype=np.float32), (len(texts), 1))
    vectorizer = ResumeVectorizer.__new__(ResumeVectorizer)
    vectorizer.model, vectorizer.device = Model(), "cpu"
    text = " Interoperability; final certificate!"
    vectorizer.encode([text])
    assert "".join(vectorizer.model.seen) == text
    assert all(len(part) + 2 <= 6 for part in vectorizer.model.seen)


@pytest.mark.parametrize("raw", [False, True])
def test_context_overflow_does_not_repeat_on_base(raw):
    req = agent.EvaluateRequest(jd_text="JD", resume_text="visible raw" if raw else "",
        parsed_resume=None if raw else ParsedResumeSchema(basics={"name": "Example"}))
    with patch.object(agent, "generate_model_response", side_effect=ModelInputTooLongError("too long")) as generate:
        with pytest.raises(ModelInputTooLongError): agent.evaluate_sync(req)
    assert generate.call_count == 1


@pytest.mark.parametrize("token_count,accepted", [(8192, True), (8193, False)])
def test_exact_scoring_input_budget_before_device_or_generation(monkeypatch, token_count, accepted):
    import torch
    class Inputs(dict):
        @property
        def input_ids(self): return self["input_ids"]
        def to(self, device):
            assert accepted, "overlong input must not reach device placement"
            return self
    class Tokenizer:
        eos_token_id = 1
        def apply_chat_template(self, *args, **kwargs): return "synthetic prompt"
        def __call__(self, *args, **kwargs):
            return Inputs(input_ids=torch.ones((1, token_count), dtype=torch.long))
        def decode(self, *args, **kwargs): return "score-output"
    model = Mock()
    model.generate.return_value = torch.ones((1, token_count + 1), dtype=torch.long)
    monkeypatch.setattr(agent.ModelEngine, "tokenizer", Tokenizer())
    monkeypatch.setattr(agent.ModelEngine, "model", model)
    monkeypatch.setattr(agent.ModelEngine, "device", "cpu")
    if accepted:
        assert agent.generate_model_response([]) == "score-output"
        assert model.generate.call_count == 1
    else:
        with pytest.raises(ModelInputTooLongError): agent.generate_model_response([])
        assert model.generate.call_count == 0


@pytest.fixture
def anyio_backend(): return "asyncio"


@pytest.mark.anyio
async def test_context_overflow_has_specific_nonretryable_client_error(monkeypatch):
    class Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, **kwargs):
            request = httpx.Request("POST", url)
            response = httpx.Response(422, request=request, json={"detail": {
                "error_type": "MODEL_INPUT_TOO_LONG", "message": "输入长度超限"}})
            response.raise_for_status()
    monkeypatch.setattr(ocr_client.AIModelClient, "_pending_inference", {})
    monkeypatch.setattr(ocr_client.httpx, "AsyncClient", Client)
    drain = AsyncMock()
    monkeypatch.setattr(ocr_client.AIModelClient, "drain_inference", drain)
    with pytest.raises(ocr_client.AIModelServiceError) as caught:
        await ocr_client.AIModelClient.call_decision_service("JD", "visible facts")
    assert caught.value.error_type == "MODEL_INPUT_TOO_LONG"
    assert caught.value.retryable is False
    assert drain.await_count == 0
    failure = build_candidate_failure("id", "resume.pdf", "decision", caught.value)
    assert failure["error"]["type"] == "MODEL_INPUT_TOO_LONG"
    assert failure["error"]["retryable"] is False


@pytest.mark.anyio
async def test_scoring_endpoint_preserves_context_error_type(monkeypatch):
    monkeypatch.setattr(agent, "evaluate_sync", Mock(side_effect=ModelInputTooLongError("too long")))
    req = agent.EvaluateRequest(jd_text="JD", resume_text="visible facts", job_id="jd-overflow-test")
    with pytest.raises(agent.HTTPException) as caught:
        await agent.evaluate_candidate(req)
    assert caught.value.status_code == 422
    assert caught.value.detail["error_type"] == "MODEL_INPUT_TOO_LONG"
