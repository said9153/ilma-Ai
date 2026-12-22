"""Web research: খোঁজা (SearXNG), library-র সঠিক version (package registry), page পড়া।

নিরাপত্তা: server শুধু public internet-এর page পড়ে। VPS-এর ভেতরের ঠিকানা
(localhost, 10.x, 192.168.x, 169.254.x, docker-এর অন্য container) সবসময় আটকানো।
"""
import asyncio
import ipaddress
import re
import socket

import httpx

MAX_REDIRECTS = 3
USER_AGENT = "Mozilla/5.0 (compatible; IlmaAI/1.0)"
TEXT_TYPES = ("text/html", "text/plain", "application/xhtml+xml")


class BlockedURL(Exception):
    """ঠিকানাটা পড়া নিরাপদ না (ভেতরের নেটওয়ার্ক বা অচেনা scheme)।"""


async def _resolve(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [i[4][0] for i in infos]


def _public(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%")[0])
    return ip.is_global and not ip.is_multicast


async def check_url(url: str, resolve=None) -> None:
    try:
        u = httpx.URL(url)
    except Exception as e:  # noqa: BLE001
        raise BlockedURL(f"bad url: {url}") from e
    if u.scheme not in ("http", "https") or not u.host:
        raise BlockedURL(f"not http(s): {url}")
    try:
        addrs = [str(ipaddress.ip_address(u.host))]
    except ValueError:
        try:
            addrs = await (resolve or _resolve)(u.host)
        except OSError as e:
            raise BlockedURL(f"cannot resolve {u.host}") from e
    if not addrs or not all(_public(a) for a in addrs):
        raise BlockedURL(f"not a public address: {u.host}")


async def safe_get(client: httpx.AsyncClient, url: str, *, max_bytes: int = 1_000_000,
                   timeout: float = 8.0, resolve=None) -> tuple[str, str, bytes]:
    """(শেষ URL, content-type, body)। redirect নিজে অনুসরণ, প্রতিবার আবার যাচাই।"""
    async with asyncio.timeout(timeout):
        for _ in range(MAX_REDIRECTS + 1):
            await check_url(url, resolve)
            async with client.stream("GET", url, follow_redirects=False, timeout=timeout,
                                     headers={"User-Agent": USER_AGENT}) as r:
                if r.is_redirect and "location" in r.headers:
                    url = str(r.url.join(r.headers["location"]))
                    continue
                r.raise_for_status()
                ctype = r.headers.get("content-type", "").lower()
                if not ctype.startswith(TEXT_TYPES):
                    raise ValueError(f"bad type: {ctype}")
                body = b""
                async for chunk in r.aiter_bytes():
                    body += chunk
                    if len(body) > max_bytes:
                        raise ValueError("too big")
                return url, ctype, body
    raise ValueError("too many redirects")


def extract_text(html: str, limit: int = 2000) -> str:
    """page-এর মূল লেখা (menu, script বাদ), limit অক্ষরে কাটা।"""
    text = ""
    try:
        import trafilatura
        text = trafilatura.extract(html, include_comments=False) or ""
    except Exception:  # noqa: BLE001
        text = ""
    if not text:
        text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]
