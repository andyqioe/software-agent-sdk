"""Concurrent requests on one LLM each keep their own span.

An agent server runs the title generation of a conversation while the agent
takes its first step, and both calls go through the agent's LLM, so one
Telemetry object serves both requests at the same time.
"""

import asyncio
import contextlib
import json
import logging
import threading
from collections.abc import Iterator

import pytest
from litellm.types.utils import Choices, Message, ModelResponse, Usage
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from openhands.sdk.llm.utils.metrics import Metrics
from openhands.sdk.llm.utils.telemetry import Telemetry


LABELS = ("title", "step")


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)

    @contextlib.contextmanager
    def call_span(name: str):
        with tracer.start_as_current_span(name) as span:
            yield span

    monkeypatch.setattr("openhands.sdk.observability.laminar.llm_call_span", call_span)
    yield exporter
    provider.shutdown()


def _response(label: str) -> ModelResponse:
    return ModelResponse(
        id=f"response-{label}",
        choices=[Choices(index=0, message=Message(role="assistant", content=label))],
        model="gpt-4o",
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _outputs(exporter: InMemorySpanExporter) -> list[str]:
    """Return the reply text recorded on each finished LLM span."""
    replies = []
    for span in exporter.get_finished_spans():
        messages = json.loads(str((span.attributes or {})["gen_ai.output.messages"]))
        replies.extend(message["content"] for message in messages)
    return sorted(replies)


def _expected_outputs() -> list[str]:
    return sorted(LABELS)


def test_requests_in_two_threads_keep_their_own_spans(
    exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    telemetry = Telemetry(model_name="gpt-4o", metrics=Metrics(model_name="gpt-4o"))
    both_open = threading.Barrier(len(LABELS))
    contexts: dict[str, dict[str, str]] = {}

    def request(label: str) -> None:
        telemetry.on_request({"label": label})
        both_open.wait(timeout=10)
        contexts[label] = dict(telemetry._req_ctx)
        telemetry.on_response(_response(label))

    threads = [threading.Thread(target=request, args=(label,)) for label in LABELS]
    with caplog.at_level(logging.ERROR):
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

    assert contexts == {label: {"label": label} for label in LABELS}
    assert _outputs(exporter) == _expected_outputs()
    assert "Failed to detach context" not in caplog.text
    assert telemetry._req_ctx == {}


def test_requests_in_two_tasks_keep_their_own_spans(
    exporter: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    telemetry = Telemetry(model_name="gpt-4o", metrics=Metrics(model_name="gpt-4o"))

    async def run_both() -> None:
        both_open = asyncio.Barrier(len(LABELS))

        async def request(label: str) -> None:
            telemetry.on_request({"label": label})
            await both_open.wait()
            assert telemetry._req_ctx == {"label": label}
            telemetry.on_response(_response(label))

        await asyncio.gather(*(request(label) for label in LABELS))

    with caplog.at_level(logging.ERROR):
        asyncio.run(run_both())

    assert _outputs(exporter) == _expected_outputs()
    assert "Failed to detach context" not in caplog.text
    assert telemetry.metrics.accumulated_token_usage is not None
    assert telemetry.metrics.accumulated_token_usage.prompt_tokens == 20
