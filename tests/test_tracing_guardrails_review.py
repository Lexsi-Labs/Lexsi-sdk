"""Tracer and agent-guardrail fixes from the agent-tracing review.

session_id validation, AutoGen span filter, OpenAI Agents instrumentor versions, guardrail
names, checks that cannot run, and the OpenAI Agents guardrails with agents.Runner. The Lexsi
API client and the model are faked; nothing calls a service.
"""
import asyncio
import dataclasses
import logging
import uuid
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from lexsi_sdk.core.guardrails import _common


# ── tracer ───────────────────────────────────────────────────────────────────

tracer_mod = pytest.importorskip("lexsi_sdk.core.tracer")


@pytest.fixture
def setup_provider(monkeypatch):
    monkeypatch.setattr(tracer_mod.trace_api, "set_tracer_provider", lambda provider: None)
    monkeypatch.setattr(tracer_mod, "OTLPSpanExporter", lambda endpoint: InMemorySpanExporter())
    project = SimpleNamespace(project_name="demo")
    return lambda session_id=None, drop=None: tracer_mod.Tracer()._setup_provider(
        "Test", project, session_id, drop=drop
    )


def test_uuid_session_id_is_sent(setup_provider):
    sid = str(uuid.uuid4())
    attrs = setup_provider(sid).resource.attributes
    assert attrs["session_id"] == sid and attrs["project_name"] == "demo"


@pytest.mark.parametrize("missing", [None, "", "None"])
def test_missing_session_id_is_left_out(setup_provider, missing):
    assert "session_id" not in setup_provider(missing).resource.attributes


@pytest.mark.parametrize("bad", ["my-session-1", "1234", "not a uuid"])
def test_non_uuid_session_id_is_refused(setup_provider, bad):
    with pytest.raises(ValueError, match="session_id must be a UUID"):
        setup_provider(bad)


def test_autogen_own_spans_are_not_exported():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(
        tracer_mod._ScopeFilterSpanProcessor(SimpleSpanProcessor(exporter), tracer_mod._is_autogen_own_span)
    )
    for scope in ("autogen-core", "autogen SingleThreadedAgentRuntime", "autogen-app",
                  "openinference.instrumentation.autogen_agentchat"):
        with provider.get_tracer(scope).start_as_current_span(f"span from {scope}"):
            pass
    assert sorted(s.name for s in exporter.get_finished_spans()) == [
        "span from autogen-app",  # Lexsi's AutoGen guardrail spans
        "span from openinference.instrumentation.autogen_agentchat",
    ]


@pytest.mark.parametrize("instrumentor,agents,warns", [
    ("2.8.7", "0.3.2", True), ("1.3.0", "0.3.2", False), ("2.8.7", "0.26.0", False),
])
def test_untraceable_openai_agents_versions_warn(monkeypatch, caplog, instrumentor, agents, warns):
    versions = {"openinference-instrumentation-openai-agents": instrumentor, "openai-agents": agents}
    monkeypatch.setattr(tracer_mod, "installed_version", versions.get)
    with caplog.at_level(logging.WARNING, logger="lexsi_sdk.tracer"):
        tracer_mod._warn_if_openai_agents_untraceable()
    assert ("no OpenAI Agents spans will be traced" in caplog.text) is warns


# ── shared content helpers ───────────────────────────────────────────────────

CONVERSATION = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
    {"role": "user", "content": "my card is 4111"},
]


def test_latest_user_message_is_checked():
    assert _common.latest_user_text(CONVERSATION) == "my card is 4111"
    assert _common.latest_user_text("plain") == "plain"
    parts = [{"role": "user", "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]}]
    assert _common.latest_user_text(parts) == "a b"


def test_typed_output_is_checked_as_json():
    pydantic = pytest.importorskip("pydantic")

    class Out(pydantic.BaseModel):
        answer: str

    assert _common.output_text(Out(answer="card 4111")) == '{"answer":"card 4111"}'
    assert _common.output_text({"a": 1}) == '{"a": 1}'
    assert _common.output_text("plain") == "plain"


# ── OpenAI Agents guardrail ──────────────────────────────────────────────────

agents = pytest.importorskip("agents")
guardrails_openai = pytest.importorskip("lexsi_sdk.core.guardrails.guardrails_openai")


class FakeClient:
    """The guardrail service: one check that fails on text containing 4111."""

    def __init__(self, run_ok=True, flows=True):
        self.run_ok, self.flows = run_ok, flows
        self.posts = []

    def get(self, url):
        raise AssertionError("the guardrail must not fetch the group (keys stay on the server)")

    def post(self, url, payload=None):
        self.posts.append((url, payload))
        if not self.run_ok:
            return {"success": False, "details": "guardrail service returned 502"}
        if not self.flows:
            return {"success": True, "data": {"flow_summaries": []}}
        passed = "4111" not in str(payload["input_data"])
        return {"success": True, "data": {"flow_summaries": [
            {"flow_name": "pii", "passed": passed, "status": "passed" if passed else "failed"}]}}


def make_guard(client=None, on_error="allow", organization_id=None):
    project = SimpleNamespace(api_client=client or FakeClient(), project_name="demo", organization_id=organization_id)
    return guardrails_openai.OpenAIAgentsGuardrail(project, on_error=on_error)


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(guardrails_openai.trace, "get_tracer", lambda name: provider.get_tracer(name))
    return exporter


def apply(guard, content="hello", action="block", side="input"):
    guard.tracer = guardrails_openai.trace.get_tracer("t")
    return asyncio.run(guard._apply_guardrail_group(content, "grp", side, action, "Agent"))


def test_guardrail_reports_the_given_name():
    guard = make_guard()
    assert guard.create_input_guardrail("grp", name="pii_input").get_name() == "pii_input"
    assert guard.create_output_guardrail("grp", name="pii_output").get_name() == "pii_output"


def test_on_error_is_validated():
    with pytest.raises(ValueError, match="on_error"):
        make_guard(on_error="ignore")


@pytest.mark.parametrize("side", ["input", "output"])
def test_one_request_with_the_group_id_and_side(spans, side):
    client = FakeClient()
    apply(make_guard(client, organization_id="org-1"), "hello", side=side)
    ((url, payload),) = client.posts
    assert url.endswith("guardrails/run-parallel-agent")
    assert payload == {"project_name": "demo", "group_id": "grp", "input_data": "hello",
                       "apply_on": side, "organization_id": "org-1"}


def test_personal_project_sends_no_organization_id(spans):
    client = FakeClient()
    apply(make_guard(client), "hello")
    assert "organization_id" not in client.posts[0][1]


def test_block_trips_on_a_failed_check_and_warn_does_not(spans, caplog):
    tripped, info = apply(make_guard(), "card 4111", action="block")
    assert tripped is True and info["flow_pii"]["passed"] is False
    tripped, info = apply(make_guard(), "card 4111", action="warn")
    assert tripped is False and "flow_pii" in info
    assert apply(make_guard(), "hello")[0] is False


def test_retry_was_removed():
    guard = make_guard()
    for create in (guard.create_input_guardrail, guard.create_output_guardrail):
        with pytest.raises(ValueError, match="'retry' was removed"):
            create("grp", action="retry")
        with pytest.raises(ValueError, match="action must be one of"):
            create("grp", action="sanitize")


def test_model_and_max_retries_are_deprecated():
    project = SimpleNamespace(api_client=FakeClient(), project_name="demo", organization_id=None)
    with pytest.warns(DeprecationWarning, match="no longer used"):
        guardrails_openai.OpenAIAgentsGuardrail(project, model=object(), max_retries=2)


@pytest.mark.parametrize("client,reason", [
    (FakeClient(flows=False), "ran no checks"),
    (FakeClient(run_ok=False), "guardrail service returned 502"),
])
def test_checks_that_cannot_run_are_reported(spans, caplog, client, reason):
    with caplog.at_level(logging.WARNING, logger="lexsi_sdk.guardrails"):
        tripped, info = apply(make_guard(client))
    assert tripped is False  # on_error="allow": continues unguarded
    assert reason in info["execution_error"] and "Continuing without the checks" in caplog.text
    span = next(s for s in spans.get_finished_spans() if s.name == "guardrails:input")
    assert span.status.status_code == StatusCode.ERROR and reason in span.attributes["guardrail.error"]


@pytest.mark.parametrize("client", [FakeClient(flows=False), FakeClient(run_ok=False)])
def test_on_error_block_trips_the_guardrail(spans, client):
    tripped, _ = apply(make_guard(client, on_error="block"))
    assert tripped is True


# ── with agents.Runner (any openai-agents version) ───────────────────────────

class FakeModel(agents.Model):
    def __init__(self, text):
        self.text, self.calls = text, 0

    async def get_response(self, *args, **kwargs):
        from openai.types.responses import ResponseOutputMessage, ResponseOutputText

        self.calls += 1
        message = ResponseOutputMessage(id="m1", type="message", role="assistant", status="completed",
                                        content=[ResponseOutputText(type="output_text", text=self.text,
                                                                    annotations=[])])
        fields = {f.name for f in dataclasses.fields(agents.ModelResponse)}
        extra = {k: None for k in ("response_id", "referenceable_id", "request_id") if k in fields}
        return agents.ModelResponse(output=[message], usage=agents.Usage(), **extra)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


@pytest.fixture
def no_agents_tracing():
    agents.set_tracing_disabled(True)
    yield
    agents.set_tracing_disabled(False)


def test_runner_passes_clean_input_and_output(no_agents_tracing):
    guard = make_guard()
    agent = agents.Agent(name="A", model=FakeModel("hi"),
                         input_guardrails=[guard.create_input_guardrail("grp")],
                         output_guardrails=[guard.create_output_guardrail("grp")])
    result = asyncio.run(agents.Runner.run(agent, list(CONVERSATION[:2]) + [{"role": "user", "content": "hello"}]))
    assert result.final_output == "hi"


def test_runner_blocks_a_failing_input(no_agents_tracing):
    guard = make_guard()
    agent = agents.Agent(name="A", model=FakeModel("ok"), input_guardrails=[guard.create_input_guardrail("grp")])
    with pytest.raises(agents.InputGuardrailTripwireTriggered):
        asyncio.run(agents.Runner.run(agent, list(CONVERSATION)))


def test_runner_blocks_a_failing_output(no_agents_tracing):
    guard = make_guard()
    agent = agents.Agent(name="B", model=FakeModel("your card is 4111"),
                         output_guardrails=[guard.create_output_guardrail("grp")])
    with pytest.raises(agents.OutputGuardrailTripwireTriggered):
        asyncio.run(agents.Runner.run(agent, "q"))


def test_runner_continues_on_warn(no_agents_tracing):
    guard = make_guard()
    agent = agents.Agent(name="C", model=FakeModel("ok"),
                         input_guardrails=[guard.create_input_guardrail("grp", action="warn")])
    assert asyncio.run(agents.Runner.run(agent, list(CONVERSATION))).final_output == "ok"
