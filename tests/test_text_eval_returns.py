"""TextProject eval run methods return the API response after polling."""

import lexsi_sdk.core.text as text_module
from lexsi_sdk.core.text import TextProject


class FakeClient:
    def __init__(self, response):
        self.response = response

    def post(self, uri, payload=None):
        return self.response

    def put(self, uri, payload=None):
        return self.response


def make_project(response):
    return TextProject.model_construct(
        api_client=FakeClient(response),
        created_by="dev",
        project_name="demo",
        user_project_name="demo",
        user_workspace_name="ws",
        workspace_name="ws",
        metadata={"modality": "text"},
        organization_id=None,
    )


def response(event_id="evt-1"):
    return {
        "success": True,
        "details": {
            "run_id": "run-1",
            "event_id": event_id,
            "status": "completed",
            "existing_run": False,
        },
    }


def test_run_eval_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_module, "poll_events", lambda **kwargs: polled.append(kwargs["event_id"]))
    res = response()
    project = make_project(res)
    assert project.run_eval(config={"config_name": "cfg", "model_name": "m"}, pod="small") is res
    assert polled == ["evt-1"]


def test_run_benchmark_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_module, "poll_events", lambda **kwargs: polled.append(kwargs["event_id"]))
    res = response()
    project = make_project(res)
    assert project.run_benchmark(config={"task": "mmlu"}, config_name="bench", model_name="m") is res
    assert polled == ["evt-1"]


def test_update_config_settings_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_module, "poll_events", lambda **kwargs: polled.append(kwargs["event_id"]))
    res = response()
    project = make_project(res)
    assert project.update_config_settings(config={"config_name": "cfg"}, pod="small") is res
    assert polled == ["evt-1"]


def test_rerun_config_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_module, "poll_events", lambda **kwargs: polled.append(kwargs["event_id"]))
    res = {
        "success": True,
        "details": {"runs": [{"details": {"event_id": "evt-1"}}]},
    }
    project = make_project(res)
    assert project.rerun_config(config_name="cfg", pod="small") is res
    assert polled == ["evt-1"]


def test_rejudge_config_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_module, "poll_events", lambda **kwargs: polled.append(kwargs["event_id"]))
    res = response()
    project = make_project(res)
    assert project.rejudge_config(config_name="cfg", scorers=["accuracy"]) is res
    assert polled == ["evt-1"]


def test_add_model_to_config_returns_response(monkeypatch):
    polled = []
    monkeypatch.setattr(text_module, "poll_events", lambda **kwargs: polled.append(kwargs["event_id"]))
    res = response()
    project = make_project(res)
    assert project.add_model_to_config(config_name="cfg", model_name="m", pod="small") is res
    assert polled == ["evt-1"]
