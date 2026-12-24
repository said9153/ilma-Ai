# Ilma AI

নিজের সার্ভারে চলা coding আর chat AI। এতে website আর Android অ্যাপ (APK) দুটোই আছে, আর কোনো বাইরের AI API ব্যবহার হয় না।

## প্রজেক্টের গঠন

| ফোল্ডার | কী আছে |
|---|---|
| `server/` | Ilma AI API (FastAPI)। প্রশ্ন নিয়ে নিজের মডেলের কাছে পাঠায়, উত্তর একটু একটু করে (streaming) ফেরত দেয়, আর website দেখায় |
| `web/` | Website: চ্যাট, কোড ব্লকে কপি বাটন, পুরনো চ্যাট সেভ থাকে, মোবাইলেও চলে |
| `app/` | Android অ্যাপ (Flutter) |
| `deploy/` | HTTPS-এর জন্য Caddy সেটিং |
| `training/` | শূন্য থেকে লেখা Mini GPT, নিজের মডেল ট্রেন করা শেখার জন্য |
| `docker-compose.yml` | VPS-এ এক কমান্ডে সব চালু করার ফাইল |

## কীভাবে কাজ করে

```
Website / Android অ্যাপ  →  Caddy (HTTPS)  →  Ilma AI server  →  Ollama (মডেল)
```

## দুই মোড

| মোড | কিসের জন্য |
|---|---|
| **💬 Chat** | গল্প, পড়াশোনা, কোডিং শেখা। ছোট গেম বানালে "▶ চালাও" চাপলেই খেলা যায় |
| **&lt;/&gt; Code** | পুরো প্রজেক্ট বানানো: প্ল্যান, সব ফাইল, README। ZIP ডাউনলোড করা যায়, আর web প্রজেক্ট সাথে সাথে চালিয়ে দেখা যায় |

### 🌐 Web আর 🧠 Think

লেখার ঘরের ওপরে দুটো বোতাম:

- **🌐 Web:** উত্তরের আগে Ilma internet-এ খোঁজে, প্রথম ৩টা page পড়ে, আর উৎস সহ উত্তর দেয়: লেখায় [1] [2] চিহ্ন, নিচে link-এর তালিকা। Python, JavaScript বা Rust library-র কথা থাকলে PyPI, npm বা crates.io থেকে সঠিক সর্বশেষ version-ও নেয়। খোঁজা চলে আপনার নিজের সার্ভারের **SearXNG**-এ (docker-compose নিজেই চালায়), তাই কোনো API key বা টাকা লাগে না। server শুধু public website পড়ে, VPS-এর ভেতরের কোনো ঠিকানায় যায় না।
- **🧠 Think:** উত্তরের আগে ধাপে ধাপে ভাবে; ভাবনাটা উত্তরের ওপরে ভাঁজ-করা "ভাবনা" ঘরে দেখা যায়। Qwen3-এর মতো নিজের thinking থাকা মডেলে (যেমন `.env`-এ `FLOW_BASE=qwen3:8b`) সেটাই ব্যবহার হয়; Qwen2.5-কে ভাবতে বলা হয়। ছোট মডেলে (Spark, 1.5B) ভাবনা আর web-এর সারাংশ দুর্বল হয়; Flow বা তার বড় মডেলে ভালো।

সামনে কী কী আসছে আর কত দিন লাগবে, তার পুরো রোডম্যাপ আছে **[docs/roadmap.md](docs/roadmap.md)**-এ।

## Ilma AI মডেল পরিবার

| মডেল | কাজ |
|---|---|
| **Ilma Summit** | সবচেয়ে শক্তিশালী, কঠিন কোড আর গভীর চিন্তার জন্য |
| **Ilma Flow** | রোজকার কোডিংয়ের জন্য সেরা |
| **Ilma Spark** | সবচেয়ে দ্রুত |

**এখন তিনটা মডেলই সবার জন্য ফ্রি।** পেমেন্ট আর প্ল্যান পরে আসবে।

Website আর অ্যাপের ওপরের মেনু থেকে মডেল বেছে নেওয়া যায়। এখন ভেতরে চলছে open-source **Qwen2.5-Coder** (Apache-2.0), পুরোপুরি আপনার নিজের সার্ভারে। প্ল্যান, দাম আর কোন মডেল কত দিনে তৈরি হবে, তার পুরো হিসাব আছে **[docs/models-and-plans.md](docs/models-and-plans.md)**-এ।

---

## ১. VPS-এ চালু করা

### কেমন VPS লাগবে

| `.env`-এ চালু মডেল (`ILMA_ENABLED`) | কী লাগবে |
|---|---|
| `spark` | কমপক্ষে ৪ GB RAM, CPU-তেই চলে |
| `spark,flow` | কমপক্ষে ১৬ GB RAM |
| `spark,flow,summit` | GPU সার্ভার, ২৪ GB+ VRAM |

যেকোনো Ubuntu VPS চলবে, যেমন Hetzner, DigitalOcean, Contabo বা Vultr।

### ধাপগুলো

১. VPS-এ Docker install করুন:

```bash
curl -fsSL https://get.docker.com | sh
```

২. কোড নামান:

```bash
git clone https://github.com/said9153/ilma-Ai.git
```

```bash
cd ilma-Ai
```

৩. সেটিং ফাইল বানান, তারপর `.env` খুলে নিজের ডোমেইন বসান:

```bash
cp .env.example .env
```

```bash
nano .env
```

৪. চালু করুন:

```bash
docker compose up -d --build
```

প্রথমবার মডেল নিজে নিজে ডাউনলোড হবে, কয়েক মিনিট লাগবে। website-এর মডেল মেনুতে কত % হলো দেখা যাবে। লগ দেখতে:

```bash
docker compose logs -f server
```

৫. ব্রাউজারে আপনার ডোমেইন (অথবা `http://VPS-এর-IP`) খুলুন। বাঁদিকের নিচে সবুজ বিন্দু দেখালে Ilma AI প্রস্তুত।

**নিজের train করা মডেল:** fine-tune শেষে `export` যে `ilma-spark-1.0-q8_0.gguf` আর `Modelfile` বানায়, সেগুলো VPS-এ এনে `ollama` container-এর ভেতরে মডেল বানান (`docker compose cp` আর `docker compose exec ollama ollama create ...`), তারপর `.env`-এ `SPARK_BASE=ilma-spark:1.0` বসিয়ে `docker compose up -d` ([training/finetune/README.md](training/finetune/README.md))।

**ডোমেইন থাকলে:** DNS-এ একটা `A` record দিয়ে ডোমেইনটা VPS-এর IP-তে পয়েন্ট করুন। Caddy নিজেই ফ্রি HTTPS সার্টিফিকেট নিয়ে নেবে।

---

## ২. Android অ্যাপ (APK)

### সহজ উপায়: GitHub নিজেই APK বানাবে

১. GitHub-এ repo খুলে **Settings → Secrets and variables → Actions → Variables** এ যান। একটা variable যোগ করুন: নাম `ILMA_SERVER`, মান `https://আপনার-ডোমেইন`।

২. **Actions** ট্যাবে গিয়ে **Build APK** বেছে নিন, তারপর **Run workflow** চাপুন।

৩. কাজ শেষ হলে সেই run খুলুন। **Artifacts** অংশে **ilma-ai-apk** ডাউনলোড করুন, unzip করুন, তারপর ফোনে install করুন।

অ্যাপের ভেতরের মেনুতে **সার্ভারের ঠিকানা** অপশন আছে, সেখান থেকে পরেও ঠিকানা বদলানো যায়।

### Codemagic দিয়ে বানানো (GitHub Actions বন্ধ থাকলে)

repo-র `codemagic.yaml` ফাইলেই সব সেটিং দেওয়া আছে।

১. [codemagic.io](https://codemagic.io)-তে GitHub দিয়ে লগইন করুন।

২. **Add application** চেপে এই repo বেছে নিন। Project type: **Flutter App**, সেটিং: **codemagic.yaml**।

৩. নিজের সার্ভারের ঠিকানা বসাতে `codemagic.yaml`-এ `ILMA_SERVER` বদলান।

৪. **Start new build** চাপুন। শেষ হলে **Artifacts** থেকে `app-release.apk` ডাউনলোড করে ফোনে install করুন।

### নিজের PC-তে বানাতে চাইলে

Flutter আর Android Studio install থাকতে হবে।

```bash
cd app
```

```bash
flutter build apk --release --dart-define=ILMA_SERVER=https://আপনার-ডোমেইন
```

APK তৈরি হবে এখানে: `app/build/app/outputs/flutter-apk/app-release.apk`

### Release key দিয়ে sign করা (Play Store-এর জন্য)

`app/android/key.properties` ফাইল থাকলে release build নিজের key দিয়ে sign হয়। না থাকলে debug key দিয়ে হয়, যা শুধু নিজে install করার জন্য ঠিক আছে।

`key.properties` দেখতে এমন:

```properties
storePassword=...
keyPassword=...
keyAlias=ilma-upload
storeFile=/home/আপনার-নাম/ilma-keys/ilma-upload.jks
```

Play Store-এর জন্য AAB বানান:

```bash
flutter build appbundle --release --dart-define=ILMA_SERVER=https://আপনার-ডোমেইন
```

AAB তৈরি হবে এখানে: `app/build/app/outputs/bundle/release/app-release.aab`

**সাবধান:**
- `key.properties` আর `.jks` ফাইল কখনো Git-এ দেবেন না (`.gitignore` এগুলো আটকায়)।
- Key-এর একটা কপি Google Drive বা pen drive-এ রাখুন। Key হারালে Play Store-এ app আপডেট দিতে Google-এর কাছে নতুন key চাইতে হয়।
- Play Console-এ **Play App Signing** চালু রাখুন। তখন এই key শুধু "upload key", আর হারালে Google-এর কাছে reset করা যায়।

---

## ৩. নিজের PC-তে টেস্ট করা (ঐচ্ছিক)

১. [Ollama](https://ollama.com) install করে মডেল নামান:

```bash
ollama pull qwen2.5-coder:1.5b
```

২. সার্ভারের প্যাকেজ install করুন:

```bash
pip install -r server/requirements.txt
```

৩. সার্ভার চালু করুন:

```bash
uvicorn server.main:app --port 8000
```

ব্রাউজারে `http://localhost:8000` খুলুন। Android emulator থেকে অ্যাপ এই সার্ভারে নিজে থেকেই (`10.0.2.2:8000`) যুক্ত হবে।

---

## ৪. নিজের মডেল ট্রেন করা শেখা

`training/` ফোল্ডারে শূন্য থেকে লেখা Mini GPT আছে, ব্যাখ্যা বাংলায়। বিস্তারিত দেখুন `training/README.md`-এ।

## রোডম্যাপ

- [x] শূন্য থেকে Mini GPT (`training/`)
- [x] Ilma AI সার্ভার, website আর Android অ্যাপ
- [x] মডেল পরিবার: Spark, Flow, Summit, আর মডেল বেছে নেওয়ার মেনু
- [x] Chat মোড (HTML গেম চালানো) আর Code মোড (প্রজেক্ট বিল্ডার, ZIP, প্রিভিউ)
- [ ] Code মোডের পরের ধাপ: editor, sandbox, agent ([রোডম্যাপ](docs/roadmap.md))
- [ ] প্ল্যান আর পেমেন্ট: লগইন, প্রতিদিনের সীমা, Razorpay / bKash
- [ ] BPE tokenizer
- [ ] কোড আর বহুভাষার ডেটা জোগাড়
- [ ] LoRA দিয়ে fine-tune করে নিজের Ilma AI মডেল
- [ ] Ilma AI Think: reasoning আর RL
- [ ] Ilma AI Memory: RAG আর vector database
- [ ] Ilma AI Fix: কোড চালিয়ে error ঠিক করার agent
