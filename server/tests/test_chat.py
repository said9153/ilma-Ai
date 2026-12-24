from .conftest import events


def test_plain_chat_streams_like_before(client, fake_ollama):
    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert events(r) == [{"model": "Ilma Spark", "mode": "chat"}, {"delta": "Hi"}, {"done": True}]
    assert "think" not in fake_ollama.last_chat


from server import main, research as rs  # noqa: E402


def post(client, content="x", history=(), **kw):
    msgs = list(history) + [{"role": "user", "content": content}]
    return client.post("/api/chat", json={"messages": msgs, **kw})


def test_think_native_forwards_thinking(client, fake_ollama):
    main._thinking_cache.clear()
    fake_ollama.capabilities = ["completion", "thinking"]
    fake_ollama.chat_chunks = [{"message": {"thinking": "hmm "}}, {"message": {"thinking": "ok"}},
                               {"message": {"content": "Ans"}}, {"done": True}]
    ev = events(post(client, think=True))
    assert fake_ollama.last_chat["think"] is True
    assert ev[1:] == [{"thinking": "hmm "}, {"thinking": "ok"}, {"delta": "Ans"}, {"done": True}]


def test_think_fallback_splits_tags(client, fake_ollama):
    main._thinking_cache.clear()
    fake_ollama.chat_chunks = [{"message": {"content": "<think>t"}}, {"message": {"content": "</think>a"}},
                               {"done": True}]
    ev = events(post(client, think=True))
    assert "think" not in fake_ollama.last_chat
    assert "<think>" in fake_ollama.last_chat["messages"][0]["content"]
    assert ev[1:] == [{"thinking": "t"}, {"delta": "a"}, {"done": True}]


def test_think_off_leaves_tags_alone(client, fake_ollama):
    fake_ollama.chat_chunks = [{"message": {"content": "<think>x</think>y"}}, {"done": True}]
    ev = events(post(client))
    assert ev[1:] == [{"delta": "<think>x</think>y"}, {"done": True}]


def fake_research(sources):
    async def research(client, url, query, packages, on_status, resolve=None):
        on_status("search", query)
        on_status("read", "a.com")
        return rs.Research(query, sources, [], [])
    return research


def test_web_streams_status_sources_then_answer(client, fake_ollama, monkeypatch):
    monkeypatch.setattr(main, "SEARXNG_URL", "http://searx:8080")
    monkeypatch.setattr(rs, "research", fake_research([
        rs.Source(1, "A", "https://a.com/", "alpha"), rs.Source(2, "B", "https://b.com/", "beta")]))
    fake_ollama.plan_reply = '{"query": "react 20 hooks", "packages": []}'
    ev = events(post(client, "react-er notun version?", web=True))
    assert ev[0]["model"] == "Ilma Spark"
    assert ev[1]["status"]["kind"] == "plan"  # পরিকল্পনার আগেই কিছু দেখায়
    assert ev[2] == {"status": {"kind": "search", "text": "react 20 hooks"}}
    assert ev[3] == {"status": {"kind": "read", "text": "a.com"}}
    assert ev[4] == {"sources": [{"n": 1, "title": "A", "url": "https://a.com/"},
                                 {"n": 2, "title": "B", "url": "https://b.com/"}]}
    assert ev[5:] == [{"delta": "Hi"}, {"done": True}]
    msgs = fake_ollama.last_chat["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"]  # web-এর লেখা system-এ না
    assert msgs[-1]["content"].endswith("react-er notun version?")
    assert "[1]" in msgs[-1]["content"] and "alpha" in msgs[-1]["content"]
    assert main.PLAN_TIMEOUT <= 15
    plan = fake_ollama.requests[0]
    assert plan["stream"] is False and plan["options"]["temperature"] == 0


def test_web_without_searxng_notes_and_answers(client, fake_ollama, monkeypatch):
    monkeypatch.setattr(main, "SEARXNG_URL", "")
    ev = events(post(client, web=True))
    assert ev[1]["status"]["kind"] == "note" and "বন্ধ" in ev[1]["status"]["text"]
    assert ev[2:] == [{"delta": "Hi"}, {"done": True}]


def test_web_planning_failure_still_answers(client, fake_ollama, monkeypatch):
    monkeypatch.setattr(main, "SEARXNG_URL", "http://searx:8080")
    seen = {}

    async def research(client, url, query, packages, on_status, resolve=None):
        seen["query"] = query
        return rs.Research(query, [], [], ["x"])
    monkeypatch.setattr(rs, "research", research)
    fake_ollama.plan_reply = "garbage"
    ev = events(post(client, "my question", web=True))
    assert seen["query"] == "my question"
    assert ev[-2:] == [{"delta": "Hi"}, {"done": True}]
    assert not any("error" in e for e in ev)


def test_old_history_with_markers_ok(client, fake_ollama, monkeypatch):
    monkeypatch.setattr(main, "SEARXNG_URL", "http://searx:8080")
    monkeypatch.setattr(rs, "research", fake_research([rs.Source(1, "A", "https://a.com/", "alpha")]))
    hist = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "see [1]"}]
    r = post(client, "q2", history=hist, web=True)
    assert r.status_code == 200
    msgs = fake_ollama.last_chat["messages"]
    assert sum(m["role"] == "system" for m in msgs) == 1
    contents = [m["content"] for m in msgs if m["role"] != "system"]
    assert contents[:2] == ["q1", "see [1]"] and contents[2].endswith("q2") and "alpha" in contents[2]


def test_models_reports_web_enabled(client, monkeypatch):
    monkeypatch.setattr(main, "SEARXNG_URL", "")
    assert client.get("/api/models").json()["web_enabled"] is False
    monkeypatch.setattr(main, "SEARXNG_URL", "http://searx:8080")
    assert client.get("/api/models").json()["web_enabled"] is True


def test_thinking_model_gets_explicit_think_flags(client, fake_ollama, monkeypatch):
    main._thinking_cache.clear()
    monkeypatch.setattr(main, "SEARXNG_URL", "http://searx:8080")
    monkeypatch.setattr(rs, "research", fake_research([rs.Source(1, "A", "https://a.com/", "alpha")]))
    fake_ollama.capabilities = ["completion", "thinking"]
    post(client, web=True)  # Think বন্ধ
    assert fake_ollama.last_chat["think"] is False
    plan = [r for r in fake_ollama.requests if r.get("stream") is False][-1]
    assert plan["think"] is False


def test_web_skips_search_for_casual_chat(client, fake_ollama, monkeypatch):
    monkeypatch.setattr(main, "SEARXNG_URL", "http://searx:8080")
    called = []

    async def research(*a, **k):
        called.append(1)
        return rs.Research("q", [], [], [])
    monkeypatch.setattr(rs, "research", research)
    fake_ollama.plan_reply = '{"search": false, "query": "", "packages": []}'
    ev = events(post(client, "tahole amar sathe bangla te kotha bolun", web=True))
    assert called == []
    assert not any("sources" in e for e in ev)
    assert fake_ollama.last_chat["messages"][-1]["content"] == "tahole amar sathe bangla te kotha bolun"
    assert ev[-2:] == [{"delta": "Hi"}, {"done": True}]
