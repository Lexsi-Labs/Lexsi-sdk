import pytest

from lexsi_sdk.core import text as text_mod
from lexsi_sdk.core.text import TextProject


class FakeAPIClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, uri, payload=None):
        self.calls.append(("POST", uri, payload))
        return self.response

    def put(self, uri, payload=None):
        self.calls.append(("PUT", uri, payload))
        return self.response


def _make_project(response):
    return TextProject.model_construct(
        project_name="test-project",
        api_client=FakeAPIClient(response),
    )


def _new_run_response():
    return {
        "success": True,
        "details": {
            "run_id": "run-1",
            "event_id": "evt-1",
            "status": "completed",
            "existing_run": False,
        },
    }


def _existing_run_response():
    return {
        "success": True,
        "details": {
            "run_id": "run-existing",
            "event_id": "evt-existing",
            "status": "completed",
            "existing_run": True,
        },
    }


def test_run_eval_returns_response_after_polling(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _new_run_response()
    project = _make_project(expected)

    result = project.run_eval(config={"config_name": "cfg", "model_name": "m"}, pod="small")

    assert result == expected
    assert len(polled) == 1
    assert polled[0]["event_id"] == "evt-1"


def test_run_eval_existing_run_skips_polling_and_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _existing_run_response()
    project = _make_project(expected)

    result = project.run_eval(config={"config_name": "cfg", "model_name": "m"}, pod="small")

    assert result == expected
    assert polled == []


def test_run_eval_raises_on_failure():
    project = _make_project({"success": False, "details": "boom"})
    with pytest.raises(Exception, match="boom"):
        project.run_eval(config={"config_name": "cfg", "model_name": "m"}, pod="small")


def test_run_benchmark_returns_response_after_polling(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _new_run_response()
    project = _make_project(expected)

    result = project.run_benchmark(
        config={"task": "mmlu"},
        config_name="bench-cfg",
        pod="small",
        model_name="m",
    )

    assert result == expected
    assert len(polled) == 1
    assert polled[0]["event_id"] == "evt-1"


def test_run_benchmark_existing_run_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _existing_run_response()
    project = _make_project(expected)

    result = project.run_benchmark(
        config={"task": "mmlu"},
        config_name="bench-cfg",
        pod="small",
        model_name="m",
    )

    assert result == expected
    assert polled == []


def test_update_config_settings_returns_response_after_polling(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _new_run_response()
    project = _make_project(expected)

    result = project.update_config_settings(config={"config_name": "cfg"}, pod="small")

    assert result == expected
    assert len(polled) == 1
    assert polled[0]["event_id"] == "evt-1"


def test_rerun_config_returns_response_after_polling_last_run(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = {
        "success": True,
        "details": {
            "runs": [
                {"details": {"event_id": "evt-first"}},
                {"details": {"event_id": "evt-last"}},
            ]
        },
    }
    project = _make_project(expected)

    result = project.rerun_config(config_name="cfg", pod="small")

    assert result == expected
    assert len(polled) == 1
    assert polled[0]["event_id"] == "evt-last"


def test_rerun_config_returns_response_when_runs_empty(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = {"success": True, "details": {"runs": []}}
    project = _make_project(expected)

    result = project.rerun_config(config_name="cfg", pod="small")

    assert result == expected
    assert polled == []


def test_rejudge_config_returns_response_after_polling(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _new_run_response()
    project = _make_project(expected)

    result = project.rejudge_config(config_name="cfg", scorers=["accuracy"])

    assert result == expected
    assert len(polled) == 1
    assert polled[0]["event_id"] == "evt-1"


def test_rejudge_config_existing_run_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _existing_run_response()
    project = _make_project(expected)

    result = project.rejudge_config(config_name="cfg", scorers=["accuracy"])

    assert result == expected
    assert polled == []


def test_add_model_to_config_returns_response_after_polling(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _new_run_response()
    project = _make_project(expected)

    result = project.add_model_to_config(config_name="cfg", model_name="m2", pod="small")

    assert result == expected
    assert len(polled) == 1
    assert polled[0]["event_id"] == "evt-1"


def test_add_model_to_config_existing_run_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_mod, "poll_events", lambda **kw: polled.append(kw))
    expected = _existing_run_response()
    project = _make_project(expected)

    result = project.add_model_to_config(config_name="cfg", model_name="m2", pod="small")

    assert result == expected
    assert polled == []
