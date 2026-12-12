from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from tyloinfer.server.api import create_app
from tyloinfer.server.runtime.backend import BackendDelta, BackendError
from tyloinfer.server.protocol.models import ResponsePerformance, SamplingParams, TokenUsage
from tyloinfer.server.api.openai_compat import (
    collect_chat_completion,
    parse_chat_request,
    stream_chat_completion,
)


class _Backend:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def stream(self, **request: Any) -> AsyncIterator[BackendDelta]:
        self.requests.append(request)

        async def generate() -> AsyncIterator[BackendDelta]:
            yield BackendDelta(reasoning_delta="plan")
            yield BackendDelta(content_delta="answer")
            yield BackendDelta(finish_reason="stop")
            yield BackendDelta(
                performance=ResponsePerformance(
                    prefill_tokens=3,
                    ttft_ms=2.0,
                    prefill_ms=1.0,
                    prefill_tps=3000.0,
                    decode_ms=1.0,
                    decode_tps=2000.0,
                    generation_ms=3.0,
                    generation_tps=666.0,
                    sampling=SamplingParams(),
                )
            )
            yield BackendDelta(
                usage=TokenUsage(
                    prompt_tokens=3,
                    completion_tokens=2,
                    total_tokens=5,
                )
            )

        return generate()


class _Service:
    def __init__(self, backend: _Backend) -> None:
        self.backend = backend

    def resolve_model_alias(self, model: str) -> str:
        return model

    async def start(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    async def runtime_models(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "DeepSeek-V4-Flash"}]}

    async def advertised_models(self) -> dict[str, Any]:
        return await self.runtime_models()


def test_systemone_routes_to_the_selected_model_and_preserves_alias() -> None:
    class Backend(_Backend):
        async def decide(self, **request: Any) -> dict[str, Any]:
            self.requests.append(request)
            return {"object": "structured_decision", "model": request["model"], "answers": {}}

    class Service(_Service):
        def resolve_model_alias(self, model: str) -> str:
            return "canonical" if model == "friendly" else model

    async def run() -> None:
        backend = Backend()
        app = create_app(Service(backend))
        payload = {"model": "friendly", "state": "blue", "questions": {"color": {"type": "choice", "criteria": {"blue": None}}}}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/v1/systemone", json=payload)
            assert response.status_code == 200 and response.json()["model"] == "friendly"
            assert backend.requests == [{"model": "canonical", "payload": payload}]
            for body in ({}, {**payload, "full_vocabulary": False}, {**payload, "prefix_cache": False}):
                assert (await client.post("/v1/systemone", json=body)).status_code == 400

    asyncio.run(run())


def test_systemone_reports_unsupported_and_busy_backends() -> None:
    async def run() -> None:
        payload = {"model": "sample", "state": "x", "questions": {}}
        app = create_app(_Service(_Backend()))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post("/v1/systemone", json=payload)).status_code == 501
        class Busy(_Backend):
            async def decide(self, **request: Any) -> dict[str, Any]:
                raise BackendError("runtime_busy", "busy", status_code=409, retryable=True)
        app = create_app(_Service(Busy()))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/v1/systemone", json=payload)
            assert response.status_code == 409 and response.json()["error"]["type"] == "runtime_busy"

    asyncio.run(run())


def _request(**updates: Any):
    body: dict[str, Any] = {
        "model": "DeepSeek-V4-Flash",
        "messages": [{"role": "user", "content": "hello"}],
    }
    body.update(updates)
    return parse_chat_request(body)


def test_reasoning_none_disables_thinking_without_losing_explicit_override() -> None:
    request = _request(reasoning_effort='none')
    assert request.sampling.enable_thinking is False
    assert request.sampling.reasoning_effort is None
    assert 'enable_thinking' in request.sampling.model_fields_set
    assert _request(reasoning_effort='none', enable_thinking=True).sampling.enable_thinking is True


@pytest.mark.parametrize('stream', [False, True])
def test_agent_mtp_header_is_request_local_and_preserves_explicit_body(stream) -> None:
    async def run() -> None:
        backend = _Backend()
        app = create_app(_Service(backend))
        body = {'model': 'DeepSeek-V4-Flash', 'messages': [{'role': 'user', 'content': 'hello'}], 'stream': stream}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            for headers, update, expected in [({'X-TyloInfer-MTP': 'off'}, {}, False),
                    ({}, {}, True), ({'X-TyloInfer-MTP': 'on'}, {}, True),
                    ({'X-TyloInfer-MTP': 'on'}, {'enable_mtp': False}, False)]:
                result = await client.post('/v1/chat/completions', json={**body, **update}, headers=headers)
                assert result.status_code == 200
                assert backend.requests[-1]['sampling'].enable_mtp is expected
    asyncio.run(run())


@pytest.mark.parametrize('stream', [False, True])
def test_agent_output_budget_preserves_original_limit_before_context_clamping(stream) -> None:
    async def run() -> None:
        backend = _Backend()
        app = create_app(_Service(backend))
        body = {'model': 'test-model', 'messages': [{'role': 'user', 'content': 'hello'}], 'stream': stream}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            for budget, expected in [(None, 1), ('1', 1), ('4096', 4096), ('default', 128000)]:
                headers = {} if budget is None else {'X-TyloInfer-Output-Budget': budget}
                response = await client.post('/v1/chat/completions', json={**body, 'max_tokens': 1}, headers=headers)
                assert response.status_code == 200
                sampling = backend.requests[-1]['sampling']
                assert sampling.max_tokens == expected
                assert ('max_tokens' in sampling.model_fields_set) is (budget != 'default')
            rejected = await client.post('/v1/chat/completions', json={**body, 'max_completion_tokens': 1},
                                         headers={'X-TyloInfer-Output-Budget': '0'})
            assert rejected.status_code == 400
    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_missing_model_returns_not_found_for_both_transports(tmp_path, stream) -> None:
    from server.runtime.runtime_pool import RuntimePool
    from server.state.catalog import ModelCatalog

    async def run() -> None:
        pool = RuntimePool(ModelCatalog([]), tmp_path / "runtime")
        try:
            app = create_app(_Service(pool))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/v1/chat/completions", json={"model": "missing-model",
                    "messages": [{"role": "user", "content": "hello"}], "stream": stream})
            assert response.status_code == 404
            assert response.json()["error"]["type"] == "model_not_loaded"
            assert not pool._instances
        finally:
            await pool.aclose()

    asyncio.run(run())


def test_openai_request_sampling_defaults() -> None:
    request = _request()

    assert request.sampling.max_tokens == 128_000
    assert "max_tokens" not in request.sampling.model_fields_set
    assert request.sampling.enable_thinking is True
    assert request.sampling.enable_vision is True
    assert request.sampling.enable_mtp is True
    assert request.sampling.mtp_max_draft_tokens == 5
    assert "enable_mtp" not in request.sampling.model_fields_set


def test_openai_request_tracks_explicit_sampling_overrides() -> None:
    request = _request(
        max_tokens=512,
        max_completion_tokens=1024,
        enable_mtp=False,
        temperature=0.25,
        seed=None,
        chat_template_kwargs={"enable_thinking": False},
    )

    assert request.sampling.max_tokens == 1024
    assert _request(max_tokens=512).sampling.max_tokens == 512
    assert request.sampling.enable_mtp is False
    assert request.sampling.enable_thinking is False
    assert request.sampling.model_fields_set == {
        "enable_mtp",
        "enable_thinking",
        "max_tokens",
        "seed",
        "temperature",
    }


def test_openai_tools_accept_standard_strict_field_and_null_choice() -> None:
    request = _request(
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a value",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                    "strict": False,
                },
            }
        ],
        tool_choice=None,
    )

    assert request.tools[0].function.strict is False
    assert request.tool_choice == "auto"


def test_nonstream_response_keeps_reasoning_out_of_visible_content() -> None:
    async def run() -> None:
        result = await collect_chat_completion(_Backend(), _request())
        message = result["choices"][0]["message"]
        assert message["reasoning_content"] == "plan"
        assert message["content"] == "answer"
        assert result["usage"] == {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
        }

    asyncio.run(run())


def test_stream_uses_one_id_and_separate_reasoning_and_content_deltas() -> None:
    async def run() -> None:
        values = [
            value
            async for value in stream_chat_completion(
                _Backend(),
                _request(stream=True, stream_options={"include_usage": True}),
            )
        ]
        assert values[-1] == "data: [DONE]\n\n"
        payloads = [
            json.loads(value.removeprefix("data: "))
            for value in values[:-1]
            if value.startswith("data: ")
        ]
        ids = {payload["id"] for payload in payloads}
        assert len(ids) == 1
        assert payloads[0]["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "",
        }
        visible = [
            payload["choices"][0]["delta"]
            for payload in payloads
            if payload["choices"] and payload["choices"][0]["delta"]
        ]
        assert {"reasoning_content": "plan"} in visible
        assert {"content": "answer"} in visible
        assert all("<think>" not in json.dumps(payload) for payload in payloads)
        usage_payloads = [payload for payload in payloads if payload["choices"] == []]
        assert len(usage_payloads) == 1
        assert usage_payloads[0]["usage"]["total_tokens"] == 5
        assert usage_payloads[0]["mfq_metrics"]["prefill_tokens"] == 3

    asyncio.run(run())


def test_stream_keepalive_detects_disconnect_and_closes_backend() -> None:
    class SlowBackend:
        closed = False

        def stream(self, **_: Any) -> AsyncIterator[BackendDelta]:
            async def generate() -> AsyncIterator[BackendDelta]:
                try:
                    await asyncio.sleep(60)
                    yield BackendDelta(content_delta="too late")
                finally:
                    self.closed = True

            return generate()

    async def run() -> None:
        backend = SlowBackend()
        disconnect_checks = 0

        async def disconnected() -> bool:
            nonlocal disconnect_checks
            disconnect_checks += 1
            return disconnect_checks >= 2

        stream = stream_chat_completion(
            backend,  # type: ignore[arg-type]
            _request(stream=True),
            disconnected=disconnected,
            keepalive_seconds=0.001,
        )
        assert "\"role\":\"assistant\"" in await anext(stream)
        assert await anext(stream) == ": keep-alive\n\n"
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        assert backend.closed

    asyncio.run(run())


def test_public_openai_routes_have_readable_models_and_standard_messages() -> None:
    async def run() -> None:
        backend = _Backend()
        app = create_app(_Service(backend))  # type: ignore[arg-type]
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            models = await client.get("/v1/models")
            assert models.status_code == 200
            assert models.json() == {
                "object": "list",
                "data": [
                    {
                        "id": "DeepSeek-V4-Flash",
                        "object": "model",
                        "created": 0,
                        "owned_by": "tq",
                    }
                ],
            }
            completion = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "DeepSeek-V4-Flash",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert completion.status_code == 200
            message = completion.json()["choices"][0]["message"]
            assert message == {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "plan",
            }

    asyncio.run(run())


def test_streaming_route_rejects_failed_preflight_before_committing_200() -> None:
    class UnavailableBackend(_Backend):
        async def preflight(self, **_: Any) -> None:
            raise BackendError(
                "model_not_ready",
                "model worker exited",
                retryable=True,
                status_code=503,
            )

    async def run() -> None:
        backend = UnavailableBackend()
        app = create_app(_Service(backend))  # type: ignore[arg-type]
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "DeepSeek-V4-Flash",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            )
        assert response.status_code == 503
        assert response.headers["content-type"].startswith("application/json")
        assert response.json()["error"]["type"] == "model_not_ready"
        assert backend.requests == []

    asyncio.run(run())


def test_openai_routes_share_api_key_protection() -> None:
    async def run() -> None:
        app = create_app(_Service(_Backend()), api_key="unit-key")  # type: ignore[arg-type]
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            denied = await client.get("/v1/models")
            assert denied.status_code == 401
            allowed = await client.get(
                "/v1/models",
                headers={"Authorization": "Bearer unit-key"},
            )
            assert allowed.status_code == 200

    asyncio.run(run())
