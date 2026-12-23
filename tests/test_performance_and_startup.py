"""Tests for PlacementIQ startup efficiency, lazy imports, caching, readiness, and frontend race fixes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
DOCS_HTML = ROOT / "docs" / "index.html"
REQ_PROD = ROOT / "requirements.txt"
REQ_DEV = ROOT / "requirements-dev.txt"


def test_api_import_does_not_eagerly_import_shap_or_matplotlib() -> None:
    """Importing api.app must NOT pull shap or matplotlib into sys.modules."""
    code = (
        "import sys; import api.app; "
        "assert 'shap' not in sys.modules, 'shap was eagerly imported'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib was eagerly imported'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "OK" in proc.stdout


def test_production_requirements_exclude_dev_and_plotting_packages() -> None:
    prod_text = REQ_PROD.read_text(encoding="utf-8").lower()
    dev_text = REQ_DEV.read_text(encoding="utf-8").lower()

    for pkg in ("matplotlib", "seaborn", "pytest", "httpx"):
        assert pkg not in prod_text, f"{pkg} should not be in production requirements.txt"
        assert pkg in dev_text, f"{pkg} should be listed in requirements-dev.txt"

    # shap stays available for lazy /explain calls in production
    assert "shap" in prod_text


def test_health_returns_503_when_no_model_artifacts_available(monkeypatch, tmp_path) -> None:
    from api import app as app_module

    monkeypatch.setattr(app_module, "MODELS_DIR", tmp_path)
    with TestClient(app_module.app) as client:
        res = client.get("/health")
        assert res.status_code == 503
        body = res.json()
        assert body["status"] == "degraded"
        assert body["model_ready"] == "false"
        assert body["all_models_ready"] is False
        assert body["available_models"] == []


def test_health_reports_in_memory_loaded_models() -> None:
    from api import app as app_module

    with TestClient(app_module.app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert "loaded_models" in body
        assert "all_models_loaded" in body
        assert isinstance(body["loaded_models"], list)


def test_json_registry_cache_avoids_duplicate_disk_reads() -> None:
    from api import app as app_module

    app_module._load_json_cached.cache_clear()
    before = app_module._load_json_cached.cache_info()
    assert before.hits == 0

    reg1 = app_module._load_json(app_module.MODELS_REGISTRY_PATH)
    reg2 = app_module._load_json(app_module.MODELS_REGISTRY_PATH)
    after = app_module._load_json_cached.cache_info()

    assert reg1 == reg2
    assert after.hits >= 1


def test_resolve_and_load_model_reads_registry_once(monkeypatch) -> None:
    from api import app as app_module

    calls = 0
    orig = app_module._load_json

    def _counting_load(path: Path):
        nonlocal calls
        if path == app_module.MODELS_REGISTRY_PATH:
            calls += 1
        return orig(path)

    monkeypatch.setattr(app_module, "_load_json", _counting_load)
    model_id, model, meta = app_module._resolve_and_load_model("logistic_regression")
    assert model_id == "logistic_regression"
    assert model is not None
    assert isinstance(meta, dict)
    assert calls == 1


def test_docs_frontend_gates_initial_predict_behind_health_check() -> None:
    html = DOCS_HTML.read_text(encoding="utf-8")

    # Initial boot must NOT blindly chain loadDashboard().then(() => runPrediction())
    assert "loadDashboard().then(() => runPrediction())" not in html
    assert "checkBackendHealth()" in html
    assert "fetchWithTimeout(" in html
    assert "Dashboard metrics failed to load" in html
    assert "Backend request failed" not in html
    assert "if (healthState.ok)" in html


def test_docs_handles_float_project_keys_and_inline_favicon() -> None:
    html = DOCS_HTML.read_text(encoding="utf-8")

    # eda_summary.json uses float-string keys ("0.0", "3.0", ...); lookup must match numerically.
    assert "keys.find((k) => Number(k) === activeProj)" in html
    assert 'rates[String(activeProj)]' not in html
    # Inline SVG favicon prevents 404 console error on GitHub Pages.
    assert 'rel="icon"' in html
    assert "data:image/svg+xml" in html

