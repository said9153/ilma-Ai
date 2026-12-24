from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_compose_has_internal_searxng():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    sx = compose["services"]["searxng"]
    assert "ports" not in sx  # শুধু ভেতরের network-এ
    assert any(v.startswith("./deploy/searxng/settings.yml:") for v in sx["volumes"])
    assert any(e.startswith("SEARXNG_SECRET=${SEARXNG_SECRET") for e in sx["environment"])
    server = compose["services"]["server"]
    assert "SEARXNG_URL=http://searxng:8080" in server["environment"]
    assert "searxng" in server["depends_on"]


def test_searxng_settings_allow_json_without_literal_secret():
    text = (ROOT / "deploy" / "searxng" / "settings.yml").read_text()
    s = yaml.safe_load(text)
    assert "json" in s["search"]["formats"]
    assert s["server"]["limiter"] is False
    assert "secret_key" not in text  # SEARXNG_SECRET env থেকে আসে
