import asyncio

import httpx
import pytest

from server import research as rs

PUBLIC = "93.184.216.34"


def resolver(table):
    async def resolve(host):
        return table.get(host, [PUBLIC])
    return resolve


def client_for(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost:11434/", "http://169.254.169.254/latest",
    "http://10.0.0.5/", "http://[::1]/", "ftp://example.com/", "http://ollama:11434/",
])
def test_blocks_private_and_loopback(url):
    table = {"localhost": ["127.0.0.1"], "ollama": ["172.18.0.2"]}
    with pytest.raises(rs.BlockedURL):
        run(rs.check_url(url, resolve=resolver(table)))


def test_public_url_allowed():
    run(rs.check_url("https://example.com/x", resolve=resolver({})))


def test_blocks_when_any_address_private():
    with pytest.raises(rs.BlockedURL):
        run(rs.check_url("http://mixed.com/", resolve=resolver({"mixed.com": [PUBLIC, "192.168.1.9"]})))


def test_blocks_redirect_to_private():
    def handler(req):
        if req.url.host == "example.com":
            return httpx.Response(302, headers={"location": "http://192.168.1.1/admin"})
        return httpx.Response(200, text="secret", headers={"content-type": "text/html"})

    async def go():
        async with client_for(handler) as c:
            await rs.safe_get(c, "http://example.com/", resolve=resolver({}))
    with pytest.raises(rs.BlockedURL):
        run(go())


def test_follows_public_redirect():
    def handler(req):
        if req.url.path == "/a":
            return httpx.Response(301, headers={"location": "/b"})
        return httpx.Response(200, text="<p>ok</p>", headers={"content-type": "text/html; charset=utf-8"})

    async def go():
        async with client_for(handler) as c:
            return await rs.safe_get(c, "http://example.com/a", resolve=resolver({}))
    final, ctype, body = run(go())
    assert final == "http://example.com/b" and ctype.startswith("text/html") and body == b"<p>ok</p>"


def test_stops_after_three_redirects():
    def handler(req):
        n = int(req.url.path.strip("/") or 0)
        return httpx.Response(302, headers={"location": f"/{n + 1}"})

    async def go():
        async with client_for(handler) as c:
            await rs.safe_get(c, "http://example.com/0", resolve=resolver({}))
    with pytest.raises(ValueError, match="redirect"):
        run(go())


def test_rejects_big_and_binary():
    def big(req):
        return httpx.Response(200, content=b"a" * 1_000_001, headers={"content-type": "text/plain"})

    def pdf(req):
        return httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})

    async def go(handler):
        async with client_for(handler) as c:
            await rs.safe_get(c, "http://example.com/", resolve=resolver({}))
    with pytest.raises(ValueError, match="too big"):
        run(go(big))
    with pytest.raises(ValueError, match="bad type"):
        run(go(pdf))


def test_extract_text_cuts_and_strips():
    html = "<html><head><script>var secret=1</script></head><body><article><p>" + "word " * 1000 + "</p></article></body></html>"
    text = rs.extract_text(html)
    assert 0 < len(text) <= 2000 and "secret" not in text and "word" in text
