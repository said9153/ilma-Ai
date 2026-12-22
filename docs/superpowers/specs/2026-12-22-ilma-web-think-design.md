# Ilma AI: Web research ar Thinking — design

## উদ্দেশ্য

Ilma যেন Claude-এর মতো দুটো কাজ পারে:

1. **Web research:** দরকার হলে internet-এ খুঁজে, page পড়ে, উৎস (link) সহ উত্তর।
2. **Thinking:** উত্তরের আগে ধাপে ধাপে ভাবা, আর সেই ভাবনা আলাদা করে দেখানো।

মূল ব্যবহার, মালিকের নিজের কথায়: **code আর library-র নতুন তথ্য**। যেমন একটা library-র সর্বশেষ version, নতুন API, কোনো error-এর এখনকার সমাধান। Qwen-এর training-এর পরের তথ্য মডেল নিজে জানে না; web সেই ফাঁক ভরাবে।

## লক্ষ্য

- website আর Android app, দুই জায়গাতেই chat box-এ দুটো toggle: **🌐 Web** আর **🧠 Think**। যেকোনো একটা, দুটো, বা কোনোটাই না।
- Web চালু থাকলে:
  - উত্তরের আগে অগ্রগতি দেখায়: "🔎 খুঁজছি: …", "📄 পড়ছি: site.com"
  - উত্তরের ভেতরে [1] [2] চিহ্ন, নিচে উৎসের তালিকা (শিরোনাম + link)
  - library-র নাম থাকলে package registry (PyPI, npm, crates.io) থেকে সঠিক সর্বশেষ version আর তারিখ
- Think চালু থাকলে উত্তরের ওপরে ভাঁজ-করা "🧠 ভাবনা" ঘর থাকে, খুলে দেখা যায়; আসল উত্তর আলাদা।
- কোনো টাকা বা API key লাগবে না: search চলে নিজের সার্ভারে SearXNG-এ, docker-compose-এর নতুন একটা container হিসেবে।
- পুরনো app বা website নতুন সার্ভারের সাথেও চলে, আর নতুনগুলো পুরনো সার্ভারের সাথে: toggle নেই বা সার্ভার না বুঝলে আগের মতো সাধারণ উত্তর।

## যা করা হবে না

- মডেল নিজে বারবার খোঁজা ঠিক করবে (agent loop, tool-calling), এমন না। এক প্রশ্নে একবার search, একবারই পড়া। ছোট মডেলের (1.5B, 7B) tool-calling ভরসাযোগ্য না।
- নিজে থেকে web চালু হওয়া নেই; ব্যবহারকারী toggle দেয়।
- login-এর পেছনের page, PDF, ছবি পড়া নেই।
- নতুন মডেল train করা নেই। thinking মডেল (Qwen3) ব্যবহার ঐচ্ছিক, `.env`-এ বসানো।

## যা হলে ব্যর্থ, কাজ করলেও

- server যদি কারো কথায় VPS-এর ভেতরের ঠিকানা (localhost, 10.x, 192.168.x, 169.254.x, docker-এর অন্য container) পড়তে যায় (SSRF)।
- উৎস ছাড়া বানানো link দেখানো। [n] চিহ্ন শুধু সত্যি পড়া page-এর জন্য।
- web চালু করলে উত্তর মিনিটখানেক আটকে থাকা, কিছু না দেখিয়ে।
- search বা page না পেলে পুরো উত্তরই ব্যর্থ হওয়া। তখন জানিয়ে সাধারণ উত্তর দিতে হবে।

## সীমা

- server: FastAPI + httpx, Ollama-র `/api/chat`, NDJSON stream (`server/main.py`)। website `web/chat.js`, app `app/lib/api.dart` + `chat_screen.dart` + `message_view.dart`।
- মডেল এখন Qwen2.5-Coder 1.5B/7B/32B। context `NUM_CTX` (ডিফল্ট 8192)।
- VPS-এ RAM কম হতে পারে: SearXNG হালকা container।

## পদ্ধতি (যেগুলো ভাবা হয়েছিল)

1. **নিজের সার্ভারে SearXNG + server-এ এক-ধাপের research** (বেছে নেওয়া হয়েছে)। এক প্রশ্নে: মডেল দিয়ে search-এর কথা আর package নাম বানানো → SearXNG → সেরা কয়েকটা page পড়া → সংক্ষেপ করে context-এ → উত্তর। কোনো key বা টাকা লাগে না, আর ছোট মডেলেও চলে। খরচ: এক প্রশ্নে একবারই খোঁজা।
2. **বাইরের search API (Brave, Tavily)**: ফল ভালো, কিন্তু key আর সীমার পর টাকা লাগে; docker-compose-এ লেখা "কোনো বাইরের API নেই" নীতির বিরুদ্ধে। বাদ।
3. **মডেলের নিজের tool-calling loop**: Claude-এর সবচেয়ে কাছের, কিন্তু 1.5B/7B Qwen2.5-Coder-এ ভরসাযোগ্য না, আর ধীর। পরে বড় মডেলে আসতে পারে। এখন বাদ।

মালিক design অনুমোদন করেছেন (পদ্ধতি ১)।

## কীভাবে কাজ করবে

### অনুরোধ

`POST /api/chat`-এ দুটো নতুন ঐচ্ছিক ঘর: `web: bool = false`, `think: bool = false`।

### Stream (NDJSON, পুরনো লাইনগুলো বদলায় না)

- `{"model": …, "mode": …}`
- `{"status": {"kind": "search", "text": "<query>"}}`, `{"status": {"kind": "read", "text": "<domain>"}}`
- `{"sources": [{"n": 1, "title": …, "url": …}]}`
- `{"thinking": "<টুকরো>"}`
- `{"delta": …}`
- `{"done": true}` / `{"error": …}`

যেসব client নতুন key চেনে না, তারা আগের মতোই কাজ করে।

### Web research (এক প্রশ্নে একবার)

1. **পরিকল্পনা:** মডেলকে ছোট একটা ডাক (`num_predict` ছোট, temperature 0) দেওয়া হয়। ফেরত আসে JSON: `{"query": "...", "packages": [{"registry": "pypi|npm|crates", "name": "..."}]}`। JSON ভাঙা হলে query = ব্যবহারকারীর শেষ বার্তা, packages = []।
2. **খোঁজা:** SearXNG `GET /search?format=json&q=…&categories=general,it`। প্রথম 5টা ফল নেওয়া হয়, একই domain-এর একটার বেশি না।
3. **package registry:** প্রতিটা package-এর সর্বশেষ version আর প্রকাশের তারিখ।
   - `https://pypi.org/pypi/<name>/json`
   - `https://registry.npmjs.org/<name>/latest`
   - `https://crates.io/api/v1/crates/<name>`
   - সর্বোচ্চ ৩টা package।
4. **পড়া:** প্রথম 3টা page একসাথে পড়া হয়।
   - প্রতিটা ≤ 1 MB আর ≤ 8 সেকেন্ড; শুধু `text/html` বা `text/plain`।
   - মূল লেখা বের করা হয় (trafilatura), প্রতিটা ~2000 অক্ষরে কাটা।
   - না পড়া গেলে search-এর snippet দিয়ে চলে।
5. **উত্তর:** system prompt-এর পরে একটা context বার্তা যায়: নম্বর দেওয়া উৎস (শিরোনাম, URL, লেখা), registry-র তথ্য, আজকের তারিখ। নির্দেশ: "শুধু এই উৎস থেকে নতুন তথ্য দাও, [n] দিয়ে চিহ্নিত করো, না জানলে বলো।"
6. **ব্যর্থ হলে:** SearXNG না পেলে বা কোনো ফল না এলে `status` দিয়ে জানানো হয় ("web পাওয়া যায়নি"), আর উত্তর আসে web ছাড়া।

### নিরাপত্তা (SSRF)

- শুধু `http`/`https`। host-এর প্রতিটা DNS ঠিকানা public হতে হবে; private, loopback, link-local, multicast, reserved সব বাদ।
- redirect নিজে অনুসরণ করা হয় (সর্বোচ্চ ৩টা), প্রতিবার আবার যাচাই।
- SearXNG-এর URL শুধু config থেকে (`SEARXNG_URL`), ব্যবহারকারী বদলাতে পারে না।

### Thinking

- **মডেল নিজে thinking পারলে:** Ollama-র `/api/show` `capabilities`-এ `thinking` থাকলে (যেমন Qwen3) অনুরোধে `"think": true` যায়, আর `message.thinking` টুকরোগুলো `{"thinking": …}` হিসেবে আসে।
- **না পারলে (Qwen2.5):** system prompt-এ নির্দেশ: আগে `<think>…</think>`-এর ভেতরে ধাপে ধাপে ভাবো, তারপর উত্তর। server stream থেকে `<think>` অংশ আলাদা করে `thinking` হিসেবে পাঠায়। ট্যাগ টুকরোর মাঝখানে ভাঙলেও ঠিক থাকে।
- Think বন্ধ থাকলে কোনো পরিবর্তন নেই।

### Website আর app

- chat box-এর পাশে দুটো toggle (🌐 Web, 🧠 Think)। শেষ বেছে নেওয়াটা মনে থাকে (website: localStorage, app: store)।
- বার্তার ওপরে অগ্রগতির লাইন। ভাঁজ-করা "🧠 ভাবনা" ঘর (উত্তর আসতে থাকলে বন্ধ হয়)। নিচে "উৎস" তালিকা, link খোলা যায়। [n] চিহ্ন উৎসের link।
- পুরনো chat history ঠিক থাকে; নতুন ঘর (`thinking`, `sources`) save হয়।

### Deploy

- docker-compose-এ `searxng` service, শুধু ভেতরের network-এ (port বাইরে খোলা না)। একটা ছোট `deploy/searxng/settings.yml`: JSON format চালু, `it` category-র engine (GitHub, Stack Overflow, PyPI, npm, MDN, docs), limiter বন্ধ।
- server-এর env: `SEARXNG_URL=http://searxng:8080`। খালি হলে Web toggle-এর অনুরোধে জানানো হয় "web search বন্ধ"।
- `/api/models` জানায় web আছে কি না (`web_enabled`), যাতে app toggle লুকাতে পারে।
- নতুন dependency: `trafilatura`।

## Builder-এর হাতে ছেড়ে দেওয়া

- prompt-এর ঠিক লেখা, UI-এর রং আর জায়গা (বর্তমান style মেনে), test-এর গঠন।
- registry-র সাড়া থেকে কোন ঘর পড়া হবে।
- `<think>` parser-এর ভেতরের নকশা।
