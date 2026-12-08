"""The SPA mount: one port serves all four pages, and only when a build exists."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from conftest import make_settings


def test_without_a_build_the_api_root_explains_itself(artifacts_dir: Path) -> None:
    settings = make_settings(artifacts_dir)
    with TestClient(_app(settings)) as client:
        body = client.get("/").json()
    assert body["ui"].startswith("not bundled")
    assert body["health"] == "/api/v1/health"


def test_with_a_build_the_root_serves_index_html(artifacts_dir: Path) -> None:
    static = artifacts_dir / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>MoodLens</title>", encoding="utf-8")
    (static / "assets").mkdir()
    (static / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")

    settings = make_settings(artifacts_dir, static_dir=static)
    with TestClient(_app(settings)) as client:
        page = client.get("/")
        asset = client.get("/assets/app.js")
        health = client.get("/api/v1/health")

    assert page.status_code == 200
    assert "MoodLens" in page.text
    # Mounting at "/" must not shadow the API: routes registered earlier win.
    assert health.status_code == 200
    assert health.json()["status"] in {"ok", "degraded"}
    assert asset.status_code == 200


def test_a_static_dir_without_index_html_falls_back_to_json(artifacts_dir: Path) -> None:
    empty = artifacts_dir / "no-index"
    empty.mkdir()
    settings = make_settings(artifacts_dir, static_dir=empty)
    with TestClient(_app(settings)) as client:
        assert "ui" in client.get("/").json()


def _app(settings):  # noqa: ANN001, ANN202 - tiny local helper for readability
    from app.main import create_app

    return create_app(settings)
