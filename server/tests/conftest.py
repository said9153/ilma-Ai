"""Fake Ollama (আর বাইরের web) — httpx.MockTransport দিয়ে, কোনো নেটওয়ার্ক ছাড়া।"""
import json
import os

os.environ["AUTO_PULL"] = "0"

import httpx
import pytest
from fastapi.testclient import TestClient

from server import main

_RealClient = httpx.AsyncClient


class FakeOllama:
    def __init__(self):
        self.chat_chunks = [{"message": {"content": "Hi"}}, {"done": True}]
        self.plan_reply = '{"query": "q", "packages": []}'
        self.requests: list[dict] = []
        self.capabilities = ["completion"]
        self.installed = [m.base for m in main.MODELS.values()]
        self.web = None  # callable(request) -> httpx.Response, বাইরের host-এর জন্য

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(main.OLLAMA_URL):
            path = request.url.path
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": n} for n in self.installed]})
            if path == "/api/show":
                return httpx.Response(200, json={"capabilities": self.capabilities})
            if path == "/api/chat":
                body = json.loads(request.content)
                self.requests.append(body)
                if not body.get("stream", True):
                    return httpx.Response(200, json={"message": {"content": self.plan_reply}, "done": True})
                text = "".join(json.dumps(c) + "\n" for c in self.chat_chunks)
                return httpx.Response(200, content=text.encode())
        if self.web:
            return self.web(request)
        return httpx.Response(404)

    @property
    def last_chat(self) -> dict:
        return [r for r in self.requests if r.get("stream", True)][-1]


@pytest.fixture
def fake_ollama(monkeypatch):
    fake = FakeOllama()

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(fake.handle)
        return _RealClient(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    main._hits.clear()
    return fake


@pytest.fixture
def client(fake_ollama):
    with TestClient(main.app) as c:
        yield c


def events(resp) -> list[dict]:
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]
