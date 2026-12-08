"""OPENHANDS_OBSERVABILITY_ROOT_SCOPE=turn gives each turn of a chat its own trace.

The probe drives a real LocalConversation through a real Laminar tracer, so the
spans are the ones an OTLP backend receives.
"""

import json
import os
import subprocess
import sys
from typing import Any


SESSION_ATTRIBUTE = "lmnr.association.properties.session_id"
USER_ATTRIBUTE = "lmnr.association.properties.user_id"
TAGS_ATTRIBUTE = "lmnr.association.properties.tags"


def _probe_spans(root_scope: str) -> dict[str, Any]:
    """Run a sync turn, an async turn and an out-of-turn question; return spans."""
    os.environ["LMNR_PROJECT_API_KEY"] = "test-key"
    # A host process (such as an agent server) tags every conversation it runs.
    os.environ["OPENHANDS_OBSERVABILITY_TAGS"] = "harness,chat"
    if root_scope:
        os.environ["OPENHANDS_OBSERVABILITY_ROOT_SCOPE"] = root_scope

    import asyncio
    import tempfile
    from unittest.mock import patch

    import litellm
    from lmnr import Instruments, Laminar
    from lmnr.opentelemetry_lib.tracing import TracerWrapper
    from lmnr.opentelemetry_lib.tracing.processor import LaminarSpanProcessor
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from pydantic import SecretStr

    from openhands.sdk.agent import Agent
    from openhands.sdk.conversation import Conversation
    from openhands.sdk.llm import LLM

    Laminar.initialize(
        project_api_key="test-key",
        base_url="http://localhost",
        http_port=1,
        grpc_port=1,
        disable_batch=True,
        instruments={Instruments.LITELLM},
    )
    exporter = InMemorySpanExporter()
    span_processor = TracerWrapper.instance._span_processor
    assert isinstance(span_processor, LaminarSpanProcessor)
    span_processor.instance = SimpleSpanProcessor(exporter)

    instrumented_completion = litellm.completion
    instrumented_acompletion = litellm.acompletion
    replies = iter(["Reply one", "Reply two", "Answer"])

    def mocked_completion(**kwargs: Any):
        return instrumented_completion(**{**kwargs, "mock_response": next(replies)})

    async def mocked_acompletion(**kwargs: Any):
        return await instrumented_acompletion(
            **{**kwargs, "mock_response": next(replies)}
        )

    llm = LLM(usage_id="probe-llm", model="gpt-4o", api_key=SecretStr("test-key"))
    with (
        tempfile.TemporaryDirectory() as workspace,
        patch(
            "openhands.sdk.llm.llm.litellm_completion", side_effect=mocked_completion
        ),
        patch(
            "openhands.sdk.llm.llm.litellm_acompletion", side_effect=mocked_acompletion
        ),
    ):
        conversation = Conversation(
            agent=Agent(llm=llm, tools=[]),
            workspace=workspace,
            callbacks=[],
            user_id="user-1",
            visualizer=None,
        )
        conversation.send_message("Hello one")
        conversation.run()
        conversation.send_message("Hello two")
        # The agent server runs turns through arun().
        asyncio.run(conversation.arun())
        conversation.ask_agent("A side question")
        conversation.close()
    Laminar.flush()

    spans = exporter.get_finished_spans()
    names_by_id = {
        span.context.span_id: span.name for span in spans if span.context is not None
    }
    return {
        "conversation_id": str(conversation.id),
        "spans": [
            {
                "name": span.name,
                "parent": names_by_id.get(span.parent.span_id) if span.parent else None,
                "trace_id": span.context.trace_id if span.context else None,
                "attributes": dict(span.attributes or {}),
            }
            for span in spans
        ],
    }


def _run_probe(root_scope: str) -> dict[str, Any]:
    # Subprocess: Laminar.initialize() flips process-global tracing on for good,
    # which would change every later test in this worker.
    result = subprocess.run(
        [sys.executable, __file__, root_scope],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def _roots(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [span for span in spans if span["name"] == "conversation"]


def test_turn_scope_gives_each_turn_its_own_trace() -> None:
    result = _run_probe("turn")
    spans = result["spans"]
    roots = _roots(spans)

    # Two chat turns and the out-of-turn question each get one root.
    assert len(roots) == 3
    assert len({root["trace_id"] for root in roots}) == 3
    for root in roots:
        assert root["parent"] is None
        assert root["attributes"][SESSION_ATTRIBUTE] == result["conversation_id"]
        assert root["attributes"][USER_ATTRIBUTE] == "user-1"
        assert sorted(root["attributes"][TAGS_ATTRIBUTE]) == ["chat", "harness"]

    first, second, question = sorted(
        roots, key=lambda root: root["attributes"].get("lmnr.span.input", "~")
    )
    assert json.loads(first["attributes"]["lmnr.span.input"]) == "Hello one"
    assert json.loads(first["attributes"]["lmnr.span.output"]) == "Reply one"
    assert json.loads(second["attributes"]["lmnr.span.input"]) == "Hello two"
    assert json.loads(second["attributes"]["lmnr.span.output"]) == "Reply two"
    assert "lmnr.span.input" not in question["attributes"]

    # Every other span sits in the trace of the turn that made it.
    traces = {root["trace_id"] for root in roots}
    for span in spans:
        assert span["trace_id"] in traces, span["name"]
    sends = [span for span in spans if span["name"] == "conversation.send_message"]
    assert [span["trace_id"] for span in sends] == [
        first["trace_id"],
        second["trace_id"],
    ]
    run = next(span for span in spans if span["name"] == "conversation.run")
    arun = next(span for span in spans if span["name"] == "conversation.arun")
    assert run["trace_id"] == first["trace_id"]
    assert arun["trace_id"] == second["trace_id"]
    for span in [*sends, run, arun]:
        assert span["parent"] == "conversation"
    ask = next(span for span in spans if span["name"] == "conversation.ask_agent")
    assert ask["trace_id"] == question["trace_id"]


def test_default_scope_keeps_one_trace_per_conversation() -> None:
    result = _run_probe("")
    spans = result["spans"]
    roots = _roots(spans)

    assert len(roots) == 1
    assert "lmnr.span.input" not in roots[0]["attributes"]
    assert sorted(roots[0]["attributes"][TAGS_ATTRIBUTE]) == ["chat", "harness"]
    assert {span["trace_id"] for span in spans} == {roots[0]["trace_id"]}


if __name__ == "__main__":
    print(json.dumps(_probe_spans(sys.argv[1] if len(sys.argv) > 1 else "")))
