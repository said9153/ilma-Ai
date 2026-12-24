# Ilma Web research + Thinking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ilma chat gets two toggles — 🌐 Web (one-shot search + read + cited answer, library versions from registries) and 🧠 Think (visible reasoning) — in the server, the website and the Android app.

**Architecture:** Two new server modules: `server/research.py` (planning, SearXNG, registries, SSRF-safe page reading, context) and `server/thinking.py` (`<think>` splitter). `server/main.py` wires them into `/api/chat`, which streams new NDJSON keys (`status`, `sources`, `thinking`) next to the old ones. Clients ignore unknown keys, so old clients keep working. The website gets a pure `web/stream.js` (event → reply state); the app gets a `ChatEvent` stream.

**Tech Stack:** FastAPI, httpx, trafilatura, pytest (server); vanilla ES modules + `node --test` (web); Flutter/Dart (app); SearXNG container (deploy).

**Spec:** `docs/superpowers/specs/2026-12-22-ilma-web-think-design.md`

## Global Constraints

- Request: `web: bool = False`, `think: bool = False` on `ChatRequest`; absent = today's behaviour exactly.
- Stream lines: `{"status": {"kind": "search"|"read"|"note", "text": str}}`, `{"sources": [{"n": int, "title": str, "url": str}]}`, `{"thinking": str}`; existing `model`/`delta`/`done`/`error` unchanged.
- Search: SearXNG `GET {SEARXNG_URL}/search?format=json&q=…&categories=general,it`; top 5 results, max 1 per domain; read the first 3 pages in parallel.
- Page limits: ≤ 1 MB, ≤ 8 s, only `text/html` or `text/plain`, text cut to ~2000 chars; failure → use the search snippet.
- Registries: `https://pypi.org/pypi/<name>/json`, `https://registry.npmjs.org/<name>/latest`, `https://crates.io/api/v1/crates/<name>`; at most 3 packages.
- SSRF: only http/https; every resolved address must be public (`ipaddress` `is_global`, not multicast); redirects followed manually, max 3, each re-checked. `SEARXNG_URL` comes only from env.
- Planning call: small `num_predict`, temperature 0, JSON `{"query": str, "packages": [{"registry": "pypi|npm|crates", "name": str}]}`; bad JSON → query = last user message, packages = [].
- Thinking: Ollama `/api/show` `capabilities` contains `"thinking"` → send `"think": true`, forward `message.thinking`; otherwise prompt for `<think>…</think>` and split server-side, robust to tags split across chunks.
- No web search when `SEARXNG_URL` is empty: emit status note "web search বন্ধ", answer without web.
- `/api/models` gains `web_enabled: bool`.
- Secrets/keys: none. No external paid API.

## Review Focus

1. Model emits `<think>` but never closes it (or Think is off and a model still emits `<think>`) → user must still see an answer: at stream end, unclosed thinking is flushed as thinking and, if no answer text came at all, as the answer. Test in Task 2.
2. A search result URL that resolves to a private address (e.g. `http://169.254.169.254/`, `http://localhost:11434`) or redirects to one → skipped, snippet used. Test in Task 3.
3. SearXNG reachable but returns 0 results or non-JSON → status note + plain answer, no error line. Test in Task 4.
4. History from older chats contains assistant messages with `[n]` markers and no sources → nothing breaks; context message is only added to the current turn. Test in Task 5.
5. Old saved chats in the website/app with no `thinking`/`sources` fields load and render. Tests in Tasks 7 and 8.

---

### Task 1: Server test harness

**Files:**
- Create: `server/requirements-dev.txt` (`-r requirements.txt`, `pytest`, `pytest-asyncio`)
- Create: `server/tests/__init__.py`, `server/tests/conftest.py`
- Create: `server/tests/test_chat.py`
- Create: `.github/workflows/server-tests.yml` (python 3.12, install dev reqs, `pytest server/tests -q`; plus a `node --test web/tests` step)

**Interfaces:**
- Produces: fixture `fake_ollama(monkeypatch)` returning an object with `.chat_chunks: list[dict]` (NDJSON chunks the fake `/api/chat` streams), `.requests: list[dict]` (bodies received), `.capabilities: list[str]` (for `/api/show`), `.installed: list[str]`; it patches `httpx.AsyncClient` used by `server.main` via an `httpx.MockTransport`. Fixture `client` = `fastapi.testclient.TestClient(server.main.app)` with `AUTO_PULL` off. Helper `events(resp) -> list[dict]`.

- [ ] **Step 1:** Write `test_plain_chat_streams_like_before`: with chunks `[{"message":{"content":"Hi"}},{"done":true}]`, POST `/api/chat` `{"messages":[{"role":"user","content":"x"}]}` → events `[{"model":"Ilma Spark","mode":"chat"},{"delta":"Hi"},{"done":True}]`, and the request body has no `"think"` key.
- [ ] **Step 2:** Run `server/.venv/bin/pytest server/tests -q`. Expected: PASS once the fixture works (this pins current behaviour; if it fails, the fixture is wrong).
- [ ] **Step 3:** Commit `server: add test harness`.

### Task 2: `<think>` splitter

**Files:** Create `server/thinking.py`; Test `server/tests/test_thinking.py`

**Interfaces:**
- Produces: `class ThinkSplitter` with `feed(text: str) -> list[tuple[str, str]]` and `flush() -> list[tuple[str, str]]`; tuples are `("thinking"|"delta", text)`; empty texts never emitted.

- [ ] **Step 1:** Tests:
  - `test_splits_think_block`: feed `"<think>a b</think>answer"` → joined thinking `"a b"`, delta `"answer"`.
  - `test_tags_split_across_chunks`: feed `"<thi"`, `"nk>x</th"`, `"ink>y"` → thinking `"x"`, delta `"y"`.
  - `test_no_tag_is_all_answer`: `"hello <b>"` → only delta `"hello <b>"` (after flush).
  - `test_unclosed_think_flushes_as_answer_when_nothing_else`: feed `"<think>only"`; `flush()` → contains `("thinking","only")` and `("delta","only")`.
  - `test_leading_whitespace_before_think_ok`: `"\n <think>t</think>a"` → thinking `"t"`, delta `"a"`.
- [ ] **Step 2:** Run `pytest server/tests/test_thinking.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement. A `<think>` is only recognised at the start of the answer (after whitespace); hold back a trailing partial tag prefix until the next feed.
- [ ] **Step 4:** Run again. Expected: PASS. Commit `server: add think splitter`.

### Task 3: Safe fetch + page reading

**Files:** Create `server/research.py`; Test `server/tests/test_research.py`; Modify `server/requirements.txt` (+ `trafilatura==2.0.0`)

**Interfaces:**
- Produces:
  - `class BlockedURL(Exception)`
  - `async def check_url(url: str, resolve=None) -> None` — raises `BlockedURL`; `resolve(host) -> list[str]` defaults to `loop.getaddrinfo`.
  - `async def safe_get(client: httpx.AsyncClient, url: str, *, max_bytes=1_000_000, timeout=8.0, resolve=None) -> tuple[str, str, bytes]` → `(final_url, content_type, body)`; raises `BlockedURL`, `httpx.HTTPError`, or `ValueError("too big"|"bad type")`.
  - `def extract_text(html: str, limit=2000) -> str` (trafilatura, fallback: strip tags).
- [ ] **Step 1:** Tests (resolver injected, transport mocked):
  - `test_blocks_private_and_loopback`: `http://127.0.0.1/`, `http://localhost:11434/` (resolve→`127.0.0.1`), `http://169.254.169.254/`, `http://10.0.0.5/`, `ftp://x.com/` → `BlockedURL`.
  - `test_blocks_redirect_to_private`: public host 302 → `http://192.168.1.1/` → `BlockedURL`.
  - `test_stops_after_three_redirects`.
  - `test_rejects_big_and_binary`: body 1_000_001 bytes → `ValueError`; `application/pdf` → `ValueError`.
  - `test_extract_text_cuts_and_strips`: html with `<script>` and 5000 chars text → ≤ 2000 chars, no script content.
- [ ] **Step 2:** Run. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement. Address check: `ipaddress.ip_address(a).is_global and not .is_multicast` for every resolved address; stream the body and stop past `max_bytes`; `follow_redirects=False`, loop ≤ 3.
- [ ] **Step 4:** Run. Expected: PASS. Commit `server: add SSRF-safe page fetch`.

### Task 4: Research pipeline

**Files:** Modify `server/research.py`; Test `server/tests/test_research.py`

**Interfaces:**
- Consumes: `safe_get`, `extract_text` (Task 3).
- Produces:
  - `@dataclass Source(n: int, title: str, url: str, text: str)`
  - `@dataclass Research(query: str, sources: list[Source], packages: list[dict], notes: list[str])`; package dict `{"registry","name","version","released","url"}`
  - `def parse_plan(raw: str, fallback_query: str) -> tuple[str, list[dict]]`
  - `async def search(client, searxng_url: str, query: str, limit=5) -> list[dict]` (`{"title","url","snippet"}`, one per domain)
  - `async def package_info(client, registry: str, name: str) -> dict | None`
  - `async def research(client, searxng_url: str, query: str, packages: list[dict], on_status) -> Research` — `on_status(kind, text)` is called for `search`/`read`/`note`.
  - `def context_message(r: Research, today: str) -> str`
- [ ] **Step 1:** Tests:
  - `test_parse_plan_good_and_bad`: valid JSON (also wrapped in ```json fences) → query + packages (unknown registry dropped, max 3); garbage → `(fallback, [])`.
  - `test_search_dedupes_domains_and_limits`.
  - `test_research_reads_three_and_falls_back_to_snippet`: 5 results, page 2 raises → 3 sources, source 2 text = snippet; statuses include `("search", q)` and `("read", "<domain>")`.
  - `test_research_no_results_gives_note`: SearXNG `{"results": []}` or invalid JSON → `sources == []`, a `note` status, no exception.
  - `test_package_info_pypi_npm_crates`: mocked JSON for each → version + date; 404 → `None`.
  - `test_context_numbers_sources_and_says_today`: contains `[1]`, the URL, the date, registry version, and the instruction to cite with [n] and say when unknown.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Read fields: pypi `info.version` + `releases[version][0].upload_time`; npm `version` + (no date → `""`); crates `crate.max_stable_version` + `crate.updated_at`.
- [ ] **Step 4:** Run. Expected: PASS. Commit `server: add web research pipeline`.

### Task 5: Wire into `/api/chat`

**Files:** Modify `server/main.py`; Test `server/tests/test_chat.py`

**Interfaces:**
- Consumes: `ThinkSplitter` (Task 2), `parse_plan`, `research`, `context_message`, `Source` (Task 4).
- Produces: `ChatRequest.web`, `ChatRequest.think`; env `SEARXNG_URL` (default `""`); `async def supports_thinking(base: str) -> bool` (cached per base); `/api/models` → `web_enabled`.
- [ ] **Step 1:** Tests:
  - `test_think_native_forwards_thinking`: capabilities `["completion","thinking"]`, chunks with `message.thinking` then `content` → request has `"think": true`; events contain `{"thinking": …}` before `{"delta": …}`.
  - `test_think_fallback_splits_tags`: no thinking capability, content `"<think>t</think>a"` → system prompt mentions `<think>`; events `thinking "t"`, `delta "a"`.
  - `test_web_streams_status_sources_then_answer`: `SEARXNG_URL` set, research patched to return 2 sources → order: model, status(es), sources `[{n,title,url}]`, deltas, done; last user turn sent to Ollama is preceded by a system context message with `[1]`.
  - `test_web_without_searxng_notes_and_answers`: `SEARXNG_URL=""` → status `{"kind":"note"}`, then normal answer.
  - `test_old_history_with_markers_ok`: history with an assistant `"see [1]"` → 200, context only once.
  - `test_models_reports_web_enabled`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Order inside `stream()`: model line → (web) planning call (non-stream `/api/chat`, `format:"json"`, `options:{temperature:0,num_predict:120}`) → `research` with statuses yielded through an `asyncio.Queue` → `sources` line → main stream. Think-fallback adds to the system prompt: "Before answering, think step by step inside <think>…</think>, then give the answer." Planning/research failures only produce a `note`, never an `error`.
- [ ] **Step 4:** Run `pytest server/tests -q`. Expected: all PASS. Commit `server: web research and thinking in chat`.

### Task 6: Deploy (SearXNG) + docs

**Files:** Modify `docker-compose.yml`, `server/Dockerfile` (if trafilatura needs `lxml` wheels — check build), `README.md`; Create `deploy/searxng/settings.yml`

- [ ] **Step 1:** Test `server/tests/test_deploy.py::test_compose_has_internal_searxng`: parse compose YAML → `searxng` service exists, has no `ports`, server env has `SEARXNG_URL=http://searxng:8080`; settings.yml enables `json` in `search.formats` and `server.limiter: false`, and sets `secret_key` from env (`SEARXNG_SECRET`) not a literal.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Add `searxng: image: searxng/searxng:latest`, volume `./deploy/searxng:/etc/searxng:ro`, env `SEARXNG_SECRET=${SEARXNG_SECRET:-change-me}`; README: Web/Think section in Bangla (what it does, `SEARXNG_SECRET`, Qwen3 for real thinking).
- [ ] **Step 4:** Run. Expected: PASS. Commit `deploy: add SearXNG for web search`.

### Task 7: Website toggles and rendering

**Files:** Create `web/stream.js`, `web/tests/stream.test.mjs`; Modify `web/chat.js`, `web/index.html`, `web/style.css`, `web/icons.js` (globe, brain)

**Interfaces:**
- Produces: `export function applyEvent(reply, ev) -> reply` (mutates: `content`, `thinking`, `sources`, `status`, `model`; throws on `ev.error`); `export function renderSources(sources) -> string`; `export function linkCitations(html, sources) -> string` (turns `[n]` into `<a href=url target=_blank rel=noopener>` only for existing n).
- [ ] **Step 1:** Tests (`node --test web/tests`):
  - `applyEvent` accumulates thinking and delta, stores sources, last status, model.
  - `linkCitations` links `[1]`, leaves `[9]` without a source untouched, escapes URL quotes.
  - old reply object `{role, content}` renders without thinking/sources (no "undefined").
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement; in `chat.js` send `web`/`think` from two toggle buttons beside the composer (prefs `web`, `think` via `readPref/writePref`), hide Web when `/api/models` says `web_enabled: false`; `botHTML` shows status line while streaming, `<details class="thinking">` (open while no content yet), answer with linked citations, sources list.
- [ ] **Step 4:** Run tests. Expected: PASS. Manually check in Chromium via Playwright with a stubbed server stream (screenshot). Commit `web: web and think toggles`.

### Task 8: Android app

**Files:** Modify `app/lib/api.dart`, `app/lib/chat_screen.dart`, `app/lib/message_view.dart`, `app/lib/app_state.dart` (prefs), `app/lib/store.dart` if prefs live there; Test `app/test/api_test.dart`, `app/test/widget_test.dart`

**Interfaces:**
- Produces: `ChatMessage` gains `String? thinking`, `List<SourceRef> sources` (`SourceRef(n, title, url)`), JSON round-trip tolerant of missing fields; `ChatEvent` sealed-ish class (`DeltaEvent`, `ThinkingEvent`, `StatusEvent`, `SourcesEvent`); `IlmaApi.chat(..., bool web = false, bool think = false)` returns `Stream<ChatEvent>`; `ModelList.webEnabled`.
- [ ] **Step 1:** Tests: parse lines into events (`parseEvent(Map)`), old JSON without new fields loads, `MessageView` shows a "ভাবনা" expandable and a sources list when present.
- [ ] **Step 2:** Run `flutter test`. Expected: FAIL. (If Flutter can't be installed here, rule: verify with `dart analyze`-free review and note it.)
- [ ] **Step 3:** Implement; toggles as two `FilterChip`s above the input; links open with existing url_launcher if present, else copy-to-clipboard.
- [ ] **Step 4:** Run. Expected: PASS. Commit `app: web and think toggles`.

---

Final: full `pytest server/tests`, `node --test web/tests`, training suites untouched, then whole-branch review.
