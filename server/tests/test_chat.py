from .conftest import events


def test_plain_chat_streams_like_before(client, fake_ollama):
    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert events(r) == [{"model": "Ilma Spark", "mode": "chat"}, {"delta": "Hi"}, {"done": True}]
    assert "think" not in fake_ollama.last_chat
