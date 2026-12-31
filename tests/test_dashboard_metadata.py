import pytest

from lexsi_sdk.core import dashboard as dashboard_mod
from lexsi_sdk.core.dashboard import Dashboard
from lexsi_sdk.core.image import ImageProject
from lexsi_sdk.core.tabular import TabularProject


class FakeAPIClient:
    def __init__(self, response, token="tok-123"):
        self.response = response
        self.token = token
        self.urls = []

    def get(self, uri):
        self.urls.append(uri)
        return self.response

    def get_auth_token(self):
        return self.token


def _make_project(project_cls, response):
    return project_cls.model_construct(
        project_name="demo-proj",
        api_client=FakeAPIClient(response),
    )


@pytest.mark.parametrize("project_cls", [ImageProject, TabularProject])
def test_get_dashboard_metadata_returns_dashboard(project_cls, monkeypatch):
    monkeypatch.setattr(dashboard_mod, "display", lambda *a, **kw: None)
    response = {
        "success": True,
        "config": {
            "type": "data_drift",
            "created_at": "2026-12-31",
            "metadata": {"internal": True},
        },
        "details": {"metrics": []},
    }
    project = _make_project(project_cls, response)

    dash = project.get_dashboard_metadata("data_drift", "dash-1")

    assert isinstance(dash, Dashboard)
    assert dash.get_config() == {"type": "data_drift", "created_at": "2026-12-31"}
    assert dash.raw_data == {"metrics": []}
    assert dash.query_params == (
        "?project_name=demo-proj&type=data_drift&dashboard_id=dash-1&access_token=tok-123"
    )


@pytest.mark.parametrize("project_cls", [ImageProject, TabularProject])
def test_get_dashboard_metadata_matches_get_dashboard(project_cls, monkeypatch):
    monkeypatch.setattr(dashboard_mod, "display", lambda *a, **kw: None)
    response = {
        "success": True,
        "config": {"type": "data_drift", "created_at": "2026-12-31"},
        "details": {"metrics": []},
    }
    project = _make_project(project_cls, response)

    meta_dash = project.get_dashboard_metadata("data_drift", "dash-1")
    full_dash = project.get_dashboard("data_drift", "dash-1")

    assert meta_dash.config == full_dash.config
    assert meta_dash.raw_data == full_dash.raw_data
    assert meta_dash.query_params == full_dash.query_params


@pytest.mark.parametrize("project_cls", [ImageProject, TabularProject])
def test_get_dashboard_metadata_raises_on_failure(project_cls):
    project = _make_project(project_cls, {"success": False, "details": "not found"})

    with pytest.raises(Exception, match="not found"):
        project.get_dashboard_metadata("data_drift", "dash-1")


@pytest.mark.parametrize("project_cls", [ImageProject, TabularProject])
def test_get_dashboard_metadata_rejects_invalid_type(project_cls):
    project = _make_project(project_cls, {"success": True})

    with pytest.raises(Exception, match="is not valid type"):
        project.get_dashboard_metadata("invalid_type", "dash-1")
