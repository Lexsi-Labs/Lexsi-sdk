"""get_dashboard_metadata returns a Dashboard object, like get_dashboard."""
import pytest

from lexsi_sdk.client.client import APIClient
from lexsi_sdk.core.dashboard import Dashboard
from lexsi_sdk.core.image import ImageProject
from lexsi_sdk.core.tabular import TabularProject


class FakeClient(APIClient):
    def get(self, uri):
        assert "type=data_drift" in uri
        assert "dashboard_id=dash-1" in uri
        return {
            "success": True,
            "config": {
                "type": "data_drift",
                "created_at": "2026-01-01T00:00:00",
                "metadata": {"internal": True},
            },
            "details": {
                "metrics": [
                    {"metric": "DataDriftTable", "result": {"drift_by_columns": []}}
                ]
            },
        }

    def get_auth_token(self):
        return "jwt-token"


@pytest.fixture(autouse=True)
def no_display(monkeypatch):
    monkeypatch.setattr(Dashboard, "print_config", lambda self: None)
    monkeypatch.setattr(Dashboard, "plot", lambda self, *args, **kwargs: None)


@pytest.mark.parametrize(
    "project_cls,modality",
    [(TabularProject, "tabular"), (ImageProject, "image")],
)
def test_get_dashboard_metadata_returns_dashboard(project_cls, modality):
    project = project_cls(
        api_client=FakeClient(),
        created_by="user",
        project_name="project",
        user_project_name="project",
        user_workspace_name="workspace",
        workspace_name="workspace",
        metadata={"modality": modality},
    )

    dashboard = project.get_dashboard_metadata("data_drift", "dash-1")

    assert isinstance(dashboard, Dashboard)
    assert dashboard.get_config() == {
        "type": "data_drift",
        "created_at": "2026-01-01T00:00:00",
    }
    assert dashboard.get_raw_data()["created_at"] == "2026-01-01T00:00:00"
    assert "dashboard_id=dash-1" in dashboard.query_params
    assert "access_token=jwt-token" in dashboard.query_params
