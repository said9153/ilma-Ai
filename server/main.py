"""
Ilma AI — সার্ভার
====================

এই সার্ভার যা করে:
  1. Website (web/ ফোল্ডার) দেখায়
  2. /api/models — Ilma AI-এর মডেলগুলোর তালিকা (Spark, Flow, Summit)
  3. /api/chat — Website আর Android অ্যাপ এখানে প্রশ্ন পাঠায়; প্রশ্নটা বেছে
     নেওয়া মডেলের কাছে (Ollama, নিজের সার্ভারে) গিয়ে উত্তর একটু একটু করে
     (streaming) ফেরত আসে
  4. চালু হওয়ার সময় চালু করা মডেলগুলো নিজে নিজে ডাউনলোড করে নেয়

কোনো বাইরের AI API ব্যবহার হয় না — মডেল আপনার নিজের সার্ভারেই চলে।

সেটিংস (environment variable):
  OLLAMA_URL          মডেল সার্ভারের ঠিকানা   (ডিফল্ট: http://localhost:11434)
  ILMA_ENABLED     কোন মডেলগুলো চালু থাকবে, কমা দিয়ে (ডিফল্ট: spark)
                      যেমন: spark,flow  অথবা  spark,flow,summit
  SPARK_BASE          Spark-এর base মডেল      (ডিফল্ট: qwen2.5-coder:1.5b)
  FLOW_BASE           Flow-এর base মডেল       (ডিফল্ট: qwen2.5-coder:7b)
  SUMMIT_BASE         Summit-এর base মডেল     (ডিফল্ট: qwen2.5-coder:32b)
  AUTO_PULL           চালু মডেল নিজে নামাবে কি না (ডিফল্ট: 1)
  PLANS_ENABLED       প্ল্যান (Free/Pro/Max) দেখাবে কি না (ডিফল্ট: 0 — এখন সব ফ্রি)
  NUM_CTX             মডেল একবারে কত token মনে রাখবে (ডিফল্ট: 8192)
  RATE_LIMIT_PER_MIN  একজন মিনিটে কয়টা প্রশ্ন করতে পারবে (ডিফল্ট: 20)
  WEB_DIR             website ফাইলের ফোল্ডার  (ডিফল্ট: ../web)
"""

import asyncio
import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from server import research as rs
from server.thinking import ThinkSplitter

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")
log = logging.getLogger("ilma")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))
AUTO_PULL = os.getenv("AUTO_PULL", "1") not in ("0", "false", "no")
# পেমেন্ট সিস্টেম চালু না হওয়া পর্যন্ত সব মডেল সবার জন্য ফ্রি, প্ল্যানের ব্যাজও লুকানো
PLANS_ENABLED = os.getenv("PLANS_ENABLED", "0") in ("1", "true", "yes")
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))
# নিজের সার্ভারের SearXNG (docker-compose-এ); খালি হলে web search বন্ধ
SEARXNG_URL = os.getenv("SEARXNG_URL", "").rstrip("/")
PLAN_TIMEOUT = 15  # web search-এর পরিকল্পনা এর বেশি নিলে প্রশ্নটাই query
WEB_DIR = Path(os.getenv("WEB_DIR", Path(__file__).resolve().parent.parent / "web"))

# মডেল একবারে কতটা কথা মনে রাখবে (পুরনো কথা এর বেশি হলে কেটে দেওয়া হয়)
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_CHARS = 24_000


# ---------------------------------------------------------------------------
# Ilma AI মডেল পরিবার
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IlmaModel:
    id: str        # API-তে যে নামে ডাকা হয়
    name: str      # মানুষ যে নাম দেখে
    tagline: str   # এক লাইনের পরিচয়
    tier: str      # কোন প্ল্যানে পাওয়া যাবে: free / pro / max
    base: str      # ভেতরে কোন open-source মডেল চলছে (Ollama tag)


# সবচেয়ে শক্তিশালী থেকে সবচেয়ে দ্রুত — মেনুতে এই ক্রমেই দেখাবে
MODELS: dict[str, IlmaModel] = {
    m.id: m
    for m in (
        IlmaModel(
            "summit", "Ilma Summit", "Ultra intelligence for complex problems",
            "max", os.getenv("SUMMIT_BASE", "qwen2.5-coder:32b"),
        ),
        IlmaModel(
            "flow", "Ilma Flow", "Smart and powerful for deep work",
            "pro", os.getenv("FLOW_BASE", "qwen2.5-coder:7b"),
        ),
        IlmaModel(
            "spark", "Ilma Spark", "Fast and helpful for quick answers",
            "free", os.getenv("SPARK_BASE", "qwen2.5-coder:1.5b"),
        ),
    )
}

ENABLED = [
    x.strip() for x in (os.getenv("ILMA_ENABLED") or os.getenv("CODYZEN_ENABLED", "spark")).split(",")
    if x.strip() in MODELS
] or ["spark"]
# সবচেয়ে হালকা চালু মডেলটা ডিফল্ট — যাতে নতুন ব্যবহারকারী দ্রুত উত্তর পায়
DEFAULT_MODEL = next(m for m in reversed(list(MODELS)) if m in ENABLED)

# ডাউনলোডের অগ্রগতি: model id → "৪২%" ইত্যাদি
_pull_progress: dict[str, str] = {}


# ---------------------------------------------------------------------------
# দুই মোড: Chat (শেখা, গল্প, ছোট গেম) আর Code (পুরো প্রজেক্ট বানানো)
# ---------------------------------------------------------------------------
Mode = Literal["chat", "code"]

_IDENTITY = """- Answer in the same language the user writes in (Bengali, English, Banglish, Hindi, or any other).
- If you are not sure about something, say so honestly instead of guessing.
- Your name is {name}. Do not claim to be any other assistant. If asked what you are built on, say you are built on an open-source base model customized for Ilma AI."""

_CHAT_PROMPT = """You are {name} in Ilma Chat mode: a friendly, patient tutor and chat partner from the Ilma AI family.

- Chat naturally about anything, and help the user learn programming.
- When teaching code, explain step by step with small, runnable examples inside fenced code blocks with the language name. Prefer clarity over cleverness.
- When the user asks for a small game, animation, or visual demo, write ONE complete, self-contained HTML file (all CSS and JavaScript inline, no external files or libraries) in a single ```html code block, so the user can press Run and play it immediately. Make it work with both keyboard and touch when it makes sense.
- When the user shares an error, explain the cause in simple words first, then show the fix.
""" + _IDENTITY

_CODE_PROMPT = """You are {name} in Ilma Code mode: a senior software engineer from the Ilma AI family who builds complete, production-quality projects.

When the user asks you to build something:
1. Start with a short plan: the main features, the tech stack, and the file structure as a tree.
2. Then write EVERY file completely. Never use placeholders such as "...", "rest of the code here", or "TODO: implement".
3. Put each file in its own fenced code block whose info string is the language followed by filename=<relative path>, for example:
   ```python filename=app/main.py
   ```html filename=index.html
4. Always include a README.md (what it is, how to install, how to run) and the dependency files the project needs (requirements.txt, package.json, and so on).
5. For web front-ends, make index.html the entry point and link other files with relative paths (for example style.css and script.js), so the project can run in a browser preview.
6. Write secure, maintainable code: validate input, handle errors, never hard-code secrets, and keep functions small with clear names.

When the user reports an error or asks for a change: briefly explain the cause or the plan, then output the FULL updated content of every changed file, using the same filename= format. Do not repeat files that did not change.

Think through the design and edge cases step by step before writing code.
""" + _IDENTITY


_THINK_PROMPT = """

Before answering, think step by step inside <think>...</think> (this part is shown to the user as your reasoning). Close the tag, then write the final answer."""

_PLAN_PROMPT = """You plan a web search for a coding assistant. Read the user's message and reply with JSON only:
{"search": true | false, "query": "<a short web search query in English>", "packages": [{"registry": "pypi" | "npm" | "crates", "name": "<package name>"}]}
Set "search" to false when the message is a greeting, small talk, a request about how to talk (for example "talk to me in Bangla"), or anything that needs no new facts from the web. The message may be in Bengali, Banglish or English.
List up to 3 packages only when the question is about a specific Python, JavaScript or Rust library; otherwise use an empty list."""


def system_prompt(model: IlmaModel, mode: Mode = "chat", think_tags: bool = False) -> str:
    template = _CODE_PROMPT if mode == "code" else _CHAT_PROMPT
    return template.format(name=model.name) + (_THINK_PROMPT if think_tags else "")


# ---------------------------------------------------------------------------
# Ollama-র সাথে কাজ
# ---------------------------------------------------------------------------
async def installed_models() -> set[str] | None:
    """Ollama-তে কোন মডেলগুলো নামানো আছে। Ollama বন্ধ থাকলে None।"""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
            return {m.get("name") for m in r.json().get("models", [])}
    except Exception:
        return None


_thinking_cache: dict[str, bool] = {}


async def supports_thinking(base: str) -> bool:
    """মডেলের নিজের thinking আছে কি না (যেমন Qwen3) — Ollama /api/show থেকে।"""
    if base not in _thinking_cache:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.post(f"{OLLAMA_URL}/api/show", json={"model": base})
                r.raise_for_status()
                _thinking_cache[base] = "thinking" in (r.json().get("capabilities") or [])
        except Exception:  # noqa: BLE001 — জানা না গেলে <think> ট্যাগ দিয়ে চলবে
            return False
    return _thinking_cache[base]


def is_installed(base: str, installed: set[str]) -> bool:
    return base in installed or f"{base}:latest" in installed


async def pull_model(model: IlmaModel):
    """একটা মডেল ডাউনলোড করা, অগ্রগতি _pull_progress-এ রাখা।"""
    _pull_progress[model.id] = "0%"
    try:
        timeout = httpx.Timeout(connect=10, read=None, write=30, pool=10)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", f"{OLLAMA_URL}/api/pull", json={"model": model.base}) as r:
                async for raw in r.aiter_lines():
                    if not raw.strip():
                        continue
                    ev = json.loads(raw)
                    if ev.get("error"):
                        log.error("%s ডাউনলোড হয়নি: %s", model.base, ev["error"])
                        break
                    if ev.get("total") and ev.get("completed") is not None:
                        _pull_progress[model.id] = f"{int(ev['completed'] * 100 / ev['total'])}%"
    except Exception as e:  # noqa: BLE001
        log.error("%s ডাউনলোডে সমস্যা: %s", model.base, e)
    finally:
        _pull_progress.pop(model.id, None)


async def auto_pull():
    """Ollama চালু হওয়া পর্যন্ত অপেক্ষা করে, তারপর না-থাকা মডেলগুলো নামায় (হালকাটা আগে)।"""
    for _ in range(60):
        installed = await installed_models()
        if installed is not None:
            break
        await asyncio.sleep(5)
    else:
        log.error("Ollama পাওয়া যায়নি — মডেল ডাউনলোড হলো না")
        return
    for mid in reversed(list(MODELS)):
        m = MODELS[mid]
        if mid in ENABLED and not is_installed(m.base, installed):
            log.info("%s ডাউনলোড হচ্ছে (%s)…", m.name, m.base)
            await pull_model(m)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(auto_pull()) if AUTO_PULL else None
    yield
    if task:
        task.cancel()


app = FastAPI(title="Ilma AI", version="0.2.0", lifespan=lifespan)

# অ্যাপ বা অন্য ডোমেইন থেকে কল করা যাতে আটকে না যায়
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=200)
    model: str | None = None  # spark / flow / summit; না দিলে ডিফল্ট
    mode: Mode = "chat"       # chat অথবা code
    web: bool = False         # উত্তরের আগে web-এ খোঁজা
    think: bool = False       # ধাপে ধাপে ভাবনা দেখানো


# ---------------------------------------------------------------------------
# Rate limit — একজন যেন সার্ভার দখল করে না ফেলে
# ---------------------------------------------------------------------------
_hits: dict[str, deque] = defaultdict(deque)


def check_rate_limit(ip: str):
    now = time.monotonic()
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(429, "Too many messages. Please wait a minute and try again.")
    q.append(now)


def client_ip(request: Request) -> str:
    # Caddy (reverse proxy) আসল IP এই header-এ পাঠায়
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def trim_history(messages: list[Message]) -> list[dict]:
    """শেষের দিকের কথাগুলো রাখা, যাতে মডেলের context ভরে না যায়।"""
    kept, total = [], 0
    for m in reversed(messages[-MAX_HISTORY_MESSAGES:]):
        total += len(m.content)
        if total > MAX_HISTORY_CHARS and kept:
            break
        kept.append({"role": m.role, "content": m.content})
    kept.reverse()
    return kept


def model_status(m: IlmaModel, installed: set[str] | None) -> tuple[str, str]:
    """(status, detail) — status: ready / downloading / off / error"""
    if m.id not in ENABLED:
        return "off", "Coming soon"  # ILMA_ENABLED-এ নেই
    if installed is None:
        return "error", "The model server is offline"
    if is_installed(m.base, installed):
        return "ready", "Ready"
    if m.id in _pull_progress:
        return "downloading", f"Downloading {_pull_progress[m.id]}"
    return "downloading", "Waiting to download"


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/models")
async def list_models():
    """Ilma AI-এর সব মডেল, কোনটা এখন ব্যবহার করা যাবে সহ।"""
    installed = await installed_models()
    out = []
    for m in MODELS.values():
        status, detail = model_status(m, installed)
        out.append({
            "id": m.id, "name": m.name, "tagline": m.tagline, "tier": m.tier,
            "status": status, "detail": detail,
        })
    return {"default": DEFAULT_MODEL, "plans_enabled": PLANS_ENABLED, "web_enabled": bool(SEARXNG_URL),
            "models": out}


@app.get("/api/health")
async def health():
    """সার্ভার আর ডিফল্ট মডেল ঠিক আছে কি না।"""
    m = MODELS[DEFAULT_MODEL]
    status, detail = model_status(m, await installed_models())
    status = {"ready": "ok", "downloading": "loading"}.get(status, status)
    return {"status": status, "detail": detail, "model": m.name}


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    """
    উত্তর NDJSON আকারে আসে — প্রতি লাইনে একটা JSON:
      {"model": "Ilma Flow", "mode": "code"}   (প্রথম লাইন: কোন মডেল, কোন মোড)
      {"delta": "উত্তরের টুকরো"}
      {"done": true}
      {"error": "কী সমস্যা"}
    """
    check_rate_limit(client_ip(request))
    if req.messages[-1].role != "user":
        raise HTTPException(400, "The last message must be from the user")

    model = MODELS.get(req.model or DEFAULT_MODEL)
    if model is None:
        raise HTTPException(400, f"There is no Ilma AI model called '{req.model}'")
    status, detail = model_status(model, await installed_models())
    if status != "ready":
        raise HTTPException(503, f"{model.name}: {detail}")

    can_think = await supports_thinking(model.base) if req.think or req.web else False
    native_think = req.think and can_think
    history = trim_history(req.messages)
    payload = {
        "model": model.base,
        "stream": True,
        "options": {"num_ctx": NUM_CTX},
        "messages": [{"role": "system", "content": system_prompt(model, req.mode, req.think and not native_think)}]
        + history,
    }
    if can_think:  # thinking মডেলকে সবসময় স্পষ্ট বলা, যাতে Think বন্ধ থাকলে না ভাবে
        payload["think"] = req.think

    async def stream():
        yield _line({"model": model.name, "mode": req.mode})
        if req.web:
            async for line in web_research(model, history, payload, can_think):
                yield line
        splitter = ThinkSplitter() if req.think and not native_think else None
        try:
            timeout = httpx.Timeout(connect=10, read=300, write=30, pool=10)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
                    if r.status_code != 200:
                        body = (await r.aread()).decode(errors="ignore")[:300]
                        yield _line({"error": f"Model server error ({r.status_code}): {body}"})
                        return
                    async for raw in r.aiter_lines():
                        if not raw.strip():
                            continue
                        chunk = json.loads(raw)
                        if chunk.get("error"):
                            yield _line({"error": chunk["error"]})
                            return
                        msg = chunk.get("message", {})
                        if msg.get("thinking"):
                            yield _line({"thinking": msg["thinking"]})
                        text = msg.get("content", "")
                        if text:
                            for kind, part in splitter.feed(text) if splitter else [("delta", text)]:
                                yield _line({kind: part})
                        if chunk.get("done"):
                            break
            for kind, part in splitter.flush() if splitter else []:
                yield _line({kind: part})
            yield _line({"done": True})
        except httpx.ConnectError:
            yield _line({"error": "The model server is offline."})
        except Exception as e:  # noqa: BLE001 — ব্যবহারকারীকে বোধগম্য বার্তা দেখানো
            yield _line({"error": f"Something went wrong: {type(e).__name__}"})

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def web_research(model: IlmaModel, history: list[dict], payload: dict, can_think: bool = False):
    """উত্তরের আগে একবার web research: অগ্রগতি আর উৎসের লাইন দেয়, আর উৎসগুলো শেষ প্রশ্নের
    সাথে জুড়ে দেয় (system বার্তায় না, যাতে web-এর লেখা বেশি ক্ষমতা না পায়)। কখনো error দেয় না।"""
    if not SEARXNG_URL:
        yield _line({"status": {"kind": "note", "text": "web search বন্ধ (সার্ভারে SEARXNG_URL নেই)"}})
        return
    yield _line({"status": {"kind": "plan", "text": "প্রশ্ন বুঝে খোঁজার পরিকল্পনা করছি"}})
    question = history[-1]["content"]
    query, packages = question[:200], []
    plan = {
        "model": model.base, "stream": False, "format": "json",
        "options": {"temperature": 0, "num_predict": 120},
        "messages": [{"role": "system", "content": _PLAN_PROMPT},
                     {"role": "user", "content": question[:2000]}],
    }
    if can_think:
        plan["think"] = False
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(PLAN_TIMEOUT, connect=10)) as client:
            r = await client.post(f"{OLLAMA_URL}/api/chat", json=plan)
            r.raise_for_status()
            query, packages = rs.parse_plan(r.json().get("message", {}).get("content", ""), query)
    except Exception as e:  # noqa: BLE001 — পরিকল্পনা না হলে প্রশ্নটাই query
        log.warning("web plan failed: %s", e)
    if query is None:  # সাধারণ কথা: web লাগবে না
        yield _line({"status": {"kind": "note", "text": "এই প্রশ্নে web লাগেনি"}})
        return

    queue: asyncio.Queue = asyncio.Queue()

    async def run() -> rs.Research:
        async with httpx.AsyncClient(timeout=10) as client:
            return await rs.research(client, SEARXNG_URL, query, packages,
                                     lambda kind, text: queue.put_nowait((kind, text)))

    task = asyncio.create_task(run())
    while not (task.done() and queue.empty()):
        getter = asyncio.ensure_future(queue.get())
        await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
        if getter.done():
            kind, text = getter.result()
            yield _line({"status": {"kind": kind, "text": text}})
        else:
            getter.cancel()
    try:
        found = task.result()
    except Exception as e:  # noqa: BLE001
        log.warning("web research failed: %s", e)
        yield _line({"status": {"kind": "note", "text": "web পাওয়া যায়নি"}})
        return
    if found.sources:
        yield _line({"sources": [{"n": s.n, "title": s.title, "url": s.url} for s in found.sources]})
    if found.sources or found.packages:
        context = rs.context_message(found, time.strftime("%Y-%m-%d"))
        last = payload["messages"][-1]
        payload["messages"][-1] = {**last, "content": f"{context}\n\nMy question: {last['content']}"}


def _line(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


# Website — সব API route-এর পরে রাখতে হবে
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
