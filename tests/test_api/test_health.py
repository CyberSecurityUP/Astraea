"""Tests for the health endpoint."""

import pytest
from fastapi.testclient import TestClient

from astraea.main import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


class TestHealth:
    def test_healthz_returns_200(self, client):
        response = client.get("/healthz")
        assert response.status_code == 200

    def test_healthz_body_shape(self, client):
        data = client.get("/healthz").json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "uptime_seconds" in data
