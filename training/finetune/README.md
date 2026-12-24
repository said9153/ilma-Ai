# Ilma AI Fine-tune Pipeline

Ilma-র নিজের code মডেল বানানোর pipeline। পুরো পরিকল্পনা আছে [design document](../../docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md)-এ।

| ধাপ | কাজ | অবস্থা |
|---|---|---|
| `data` | ডেটা নামানো, পরিষ্কার করা, ভাষা অনুযায়ী মেশানো | ✅ তৈরি |
| `bangla` | কিছু উত্তরের ব্যাখ্যা বাংলায় লেখানো, কোড অপরিবর্তিত | ✅ তৈরি (GPU-তে চালানো বাকি) |
| `sft` | LoRA দিয়ে instruction training | ✅ তৈরি (GPU-তে চালানো বাকি) |
| `problems` | test-সহ সমস্যা: Python সেট লোড, তারপর ১৬টা ভাষায় যাচাই করা অনুবাদ | ✅ তৈরি (GPU আর Docker লাগে; চালানো বাকি) |
| `sample` | মডেলকে দিয়ে প্রতিটা সমস্যার কয়েকটা উত্তর লেখানো | ✅ তৈরি (GPU লাগে; চালানো বাকি) |
| `execute` | প্রতিটা উত্তর তার test-সহ আলাদা Docker container-এ চালানো | ✅ তৈরি (Docker আছে এমন যেকোনো Linux-এ) |
| `dpo` | ঠিক আর ভুল উত্তর জোড়া করে শেখানো | ✅ তৈরি (GPU লাগে; চালানো বাকি) |
| `eval` | base, SFT আর DPO মডেলের score তুলনা, আর release gate | ✅ তৈরি (GPU আর Docker লাগে; চালানো বাকি) |
| `export` | Ollama মডেল (`ilma-spark:1.0`) | ✅ |

## ডেটা ধাপ চালানো

এটা GPU মেশিনে (যেমন RunPod) চালাবেন, কারণ ডেটা Hugging Face থেকে নামে।

১. `training` ফোল্ডারে যান:

```bash
cd ilma-Ai/training
```

২. প্যাকেজ install করুন:

```bash
pip install -r finetune/requirements.txt
```

৩. কোনো ডেটাসেটে Hugging Face লগইন লাগলে token দিন (কখনো কোনো ফাইলে লিখবেন না):

```bash
export HF_TOKEN=আপনার-token
```

৪. চালান:

```bash
python -m finetune data --config finetune/configs/spark.yaml
```

## কী কী হয়, এই ক্রমে

1. **লাইসেন্স:** config-এর লাইসেন্স অনুমোদিত তালিকায় আছে কি না, আর dataset card-এর সাথে মেলে কি না। না মিললে কিছু নামানোর আগেই থেমে যায়।
2. **গোপন তথ্য:** API key, token, password, private key বা ব্যক্তিগত email থাকলে সেই উদাহরণ বাদ।
3. **মান:** খালি বা খুব ছোট উত্তর, খুব বড় লেখা, ভাঙা encoding, বা ভুল Python কোড বাদ।
4. **Duplicate:** হুবহু এক আর প্রায়-একই (MinHash) উদাহরণ বাদ।
5. **Contamination:** মূল্যায়নের প্রশ্ন (HumanEval, MBPP) ট্রেনিং ডেটায় থাকলে বাদ, যাতে score সৎ থাকে।
6. **ভাষা আর মিশ্রণ:** প্রতিটা উদাহরণের programming language চেনা। কোনো একটা ভাষা মোট ডেটার ২৫%-এর বেশি পায় না, আর ছোট ভাষাগুলো ৩ বার পর্যন্ত পুনরাবৃত্তি হয়।

## আউটপুট (`runs/spark/data/`)

| ফাইল | কী আছে |
|---|---|
| `sft.jsonl` | ট্রেনিং-এর উদাহরণ |
| `val.jsonl` | যাচাইয়ের জন্য আলাদা রাখা উদাহরণ |
| `report.md` | কোন ধাপে কতটা বাদ গেল, আর প্রতিটা ভাষায় কত উদাহরণ |
| `report.json` | একই তথ্য, প্রোগ্রামের জন্য |

`report.md`-এ `skipped_malformed` অনেক বড় হলে বুঝবেন কোনো ডেটাসেটের field-এর নাম config-এ ভুল। `spark.yaml`-এ সেই ডেটাসেটের `fields` ঠিক করুন।

## বাংলা ডেটা বানানো (`bangla`)

ডেটা ধাপের পরে, GPU মেশিনে চালাবেন। এটা বড় মডেল (Qwen2.5-Coder-32B) দিয়ে কিছু উদাহরণের প্রশ্ন আর উত্তরের ব্যাখ্যা বাংলায় নতুন করে লেখায়। প্রশ্নও বাংলা হয়, যাতে মডেল শেখে "বাংলায় প্রশ্ন, বাংলায় উত্তর"। কোড এক অক্ষরও বদলালে, লেখা বাংলা না হলে, বা উত্তর মাঝপথে কেটে গেলে, সেই উদাহরণ বাদ যায়।

মাঝপথে বন্ধ হয়ে গেলে একই command আবার চালান। যেগুলো আগে শেষ হয়েছে সেগুলো বাদ দিয়ে বাকিগুলো করবে।

১. Training-এর প্যাকেজ install করুন:

```bash
pip install -r finetune/requirements-train.txt
```

২. চালান:

```bash
python -m finetune bangla --config finetune/configs/spark.yaml
```

৩. `runs/spark/bangla/review.md` খুলে নমুনাগুলো পড়ুন। কোনোটা খারাপ লাগলে তার id-র সারি `bangla.jsonl` থেকে মুছে দিন।

কতটা উদাহরণ বাংলা হবে, তা `spark.yaml`-এর `bangla.share` ঠিক করে (শুরুতে ৫%)। বাড়ালে GPU খরচও বাড়ে।

## SFT চালানো (`sft`)

GPU মেশিনে, ডেটা (আর চাইলে বাংলা) ধাপের পরে:

```bash
python -m finetune sft --config finetune/configs/spark.yaml
```

- মাঝপথে বন্ধ হয়ে গেলে শেষ checkpoint থেকে আবার শুরু করুন (কোথা থেকে শুরু হলো, তা screen-এ দেখাবে):

```bash
python -m finetune sft --config finetune/configs/spark.yaml --resume
```

- আগের রানের checkpoint থাকলে `--resume` ছাড়া নতুন রান শুরু হবে না। ডেটা বা সেটিং বদলে নতুন করে চালাতে চাইলে আগে `runs/spark/sft/checkpoints` ফোল্ডার মুছুন।
- মডেল শুধু উত্তর লেখা শেখে। প্রশ্নের অংশে loss ধরা হয় না।
- আউটপুট `runs/spark/sft/`-এ: `adapter/` (LoRA adapter), `checkpoints/`, আর `report.json` (train loss, val loss, কত সারি গেল)।
- Flow (7B)-এর জন্য config-এ `sft.quantize_4bit: true` দিন (QLoRA), যাতে ২৪ GB GPU-তে চলে।

**এখনকার অবস্থা:** দুটো ধাপই একটা ছোট random মডেল দিয়ে CPU-তে test করা। আসল GPU-তে এখনো চালানো হয়নি।

## কোড চালিয়ে দেখা (`execute`)

মডেলের লেখা প্রতিটা উত্তর থেকে কোড বের করে, সমস্যার test জুড়ে, আলাদা Docker container-এ চালায়। তারপর লেখে কোনটা পাস করল আর কোনটা করল না। পরে `dpo` ধাপ এই ফল থেকে শেখে।

```bash
python -m finetune execute --config finetune/configs/spark.yaml
```

- **পড়ে:** `runs/spark/sample/samples.jsonl`। প্রতিটা সারিতে থাকে `id`, `problem_id`, `language`, `prompt`, `response` (মডেলের উত্তর) আর `tests`। এই ফাইল `sample` ধাপ বানায়।
- **লেখে:** `runs/spark/execute/`-এ তিনটা ফাইল।
  - `results.jsonl`: প্রতি উত্তরে একটা সারি। তাতে `status`, exit code, সময় আর output-এর শেষ অংশ থাকে।
  - `report.md`: ভাষা × status টেবিল।
  - `report.json`: একই তথ্য।
- **status:**
  - `pass`
  - `fail`: test ফেল করেছে
  - `timeout`
  - `error`: Docker বা image-এর সমস্যা। এটা কখনো `fail` হিসেবে গোনা হয় না, যাতে ভুল করে "খারাপ উত্তর" না শেখে।
  - `no_code`: উত্তরে ওই ভাষার কোড নেই
  - `unsupported`: ভাষাটা এখনো চালানো যায় না
- **মাঝপথে থেমে গেলে** একই command আবার চালান। যেগুলো আগেই `results.jsonl`-এ আছে, সেগুলো আর চলে না।

### নিরাপত্তা

মডেলের লেখা কোড অচেনা কোড, তাই প্রতিটা প্রোগ্রাম নিজের container-এ চলে:

- **network বন্ধ:** ইন্টারনেটে কিছু পাঠাতে বা নামাতে পারে না।
- **root নয়:** `nobody` (65534) user হিসেবে চলে। কোনো বিশেষ ক্ষমতা নেই (`--cap-drop ALL`, `no-new-privileges`)।
- **ফাইল-সিস্টেম read-only:** শুধু `/tmp`-এ লেখা যায়, সেটাও ছোট (`tmpfs_mb`)।
- **সীমা:** memory (`memory_mb`, swap ছাড়া), CPU (`cpus`), process সংখ্যা (`pids`, যাতে fork bomb আটকায়) আর সময় (`timeout_s`, compile-এর জন্য ভাষাভেদে একটু বেশি)।
- **শেষে container মুছে যায়** (`--rm`)। সময় পেরোলে `docker kill` দিয়ে থামানো হয়।

সব সেটিং config-এর `sandbox:` অংশে থাকে (দেখুন `configs/spark.yaml`)।

### ভাষা (১৭টা)

python, javascript, typescript, java, c, c++, c#, go, rust, php, ruby, shell, perl, r, julia, swift, dart। সব image Docker-এর official library থেকে নেওয়া, শুধু C# Microsoft-এর registry থেকে। কোন ভাষা কোন image-এ চলে, তা `finetune/sandbox/runners.py`-এ আছে। Kotlin, Scala আর Lua-র official image নেই, তাই পরে যোগ হবে।

### আগে image নামিয়ে রাখা

প্রথমবার চালানোর আগে সব image নামিয়ে রাখুন। `samples.jsonl`-এর কোনো ভাষার image না থাকলে `execute` কিছু না চালিয়েই বন্ধ হয়, আর কোন image নামাতে হবে তা বলে দেয়। চলার সময় image নিজে নামানো হয় না, যাতে বড় image নামাতে গিয়ে উত্তর ভুল করে `timeout` না হয়।

```bash
python -c "from finetune.sandbox.runners import RUNNERS, image_ref; print('\n'.join(sorted({image_ref(r, 'docker.io/library') for r in RUNNERS.values()})))" | xargs -n1 docker pull
```

Docker Hub limit দিলে নিজের mirror ব্যবহার করুন। সেজন্য config-এ `sandbox.registry` বদলান (যেমন `mirror.gcr.io/library`)।

`docker version` কাজ না করলে `execute` কিছু না চালিয়েই বন্ধ হয় (exit 1)। চলার মাঝে Docker বন্ধ হয়ে গেলে বাকি উত্তরগুলো `error` হয়, `fail` নয়। প্রোগ্রাম অনবরত print করলেও শুধু শেষের অংশ রাখা হয়, তাই মেশিনের memory ভরে না।

### Local backend শুধু test-এর জন্য

`sandbox.backend: local` দিলে কোড এই মেশিনেই চলে, কোনো container ছাড়া। network বন্ধ থাকে (`unshare`) আর timeout থাকে, কিন্তু memory বা process-এর কোনো সীমা থাকে না। তাই `ILMA_UNSAFE_LOCAL_SANDBOX=1` না দিলে এটা চলে না। আসল মডেলের উত্তর এতে কখনো চালাবেন না।

**এখনকার অবস্থা:**

- এই development মেশিনে Docker Hub থেকে image নামানো বন্ধ। তাই এখানকার Python দিয়ে একটা ছোট image বানিয়ে আসল Docker-এ python চালিয়ে দেখা হয়েছে।
  - pass/fail ঠিক আসে।
  - user 65534।
  - network বন্ধ।
  - `/` read-only।
  - timeout হলে container থাকে না।
  - fork bomb ১২৬টা process-এ থেমে যায়।
  - বেশি memory নিলে kill হয়।
- ১৭টা ভাষার আসল image দিয়ে test GitHub Actions-এর `sandbox-tests` job-এ চলবে।
- local backend দিয়ে ১২টা ভাষা এই মেশিনে test করা হয়েছে।

## সমস্যা, নমুনা আর DPO

SFT-এর পরে মডেল নিজে উত্তর লেখে, উত্তরগুলো চালিয়ে দেখা হয়, তারপর মডেল শেখে কোন উত্তর পাস করে আর কোনটা করে না। ক্রম আর command:

```bash
python -m finetune sft      --config finetune/configs/spark.yaml
python -m finetune problems --config finetune/configs/spark.yaml   # GPU + Docker
python -m finetune sample   --config finetune/configs/spark.yaml   # GPU
python -m finetune execute  --config finetune/configs/spark.yaml   # Docker
python -m finetune dpo      --config finetune/configs/spark.yaml   # GPU
```

### `problems`: test-সহ সমস্যা

- Python সমস্যার সেট (`problems.sets`) লোড হয়। আগে লাইসেন্স যাচাই হয়, তারপর HumanEval/MBPP-এর মতো eval প্রশ্নের সাথে মিল থাকলে বাদ যায়, একই প্রশ্ন দুবার থাকলে একটা রাখা হয়। শেষে প্রতিটার সঠিক সমাধান test-সহ চালিয়ে দেখা হয়; পাস না করলে বাদ।
- তারপর বড় মডেল (`problems.model`) প্রতিটা সমস্যা অন্য ১৬টা ভাষায় অনুবাদ করে: প্রশ্ন, signature, test, একটা সঠিক সমাধান আর ইচ্ছা করে একটা ভুল সমাধান।
- **অনুবাদ রাখা হয় শুধু তখন**, যখন sandbox-এ সঠিক সমাধান **পাস** করে আর ভুল সমাধান **ফেল** করে। ভুল সমাধানটা test ছাড়া একা চালালে ঠিকঠাক চলতে হয়, যাতে প্রমাণ হয় ফেলটা এসেছে test-এর যাচাই থেকে, compile error থেকে না (না হলে কারণ `wrong_broken`)। এতে এমন test বাদ যায় যা কখনো ফেল করে না, বা যার উত্তরই ভুল।
- Docker-এর সমস্যা (`sandbox_error`) অনুবাদের দোষ না: সেগুলো লেখা হয় না, আবার চালালে আবার চেষ্টা হয়। একটা chunk-এর অর্ধেকের বেশি এমন হলে ধাপ থেমে যায় (Docker বন্ধ হয়ে গেছে ধরে), যাতে বাকি GPU-র কাজ নষ্ট না হয়। Python সমস্যা যাচাইয়ের সময় একটাও এমন হলে কিছু না লিখেই থামে।
- বাদ পড়াগুলো কারণসহ `problems/rejected.jsonl`-এ থাকে আর আবার চেষ্টা করা হয় না। `problems/report.md`-এ প্রতি ভাষায় কয়টা রাখা হল আর কয়টা কেন বাদ গেল।

### `sample`: মডেলের উত্তর

- SFT adapter দিয়ে প্রতিটা সমস্যার `sample.n`টা উত্তর লেখা হয় (GPU-তে vLLM)। prompt-এ বলা থাকে: ঠিক এই signature, একটা code block, `main` বা input পড়া না।
- মডেল এসব না মানলেও চলে: উত্তর আর test আলাদা ফাইলে চালানো হয় (যেমন Java-তে `Solution.java` আর `Main.java`, Go-তে `main.go` আর `main_test.go`, C-তে মডেলের `main`-এর নাম বদলে দেওয়া)। তাই `package`, নিজের `main` বা `public class` থাকলেও সঠিক উত্তর সঠিক হিসেবেই গোনা হয়, layout-এর কারণে ফেল হয় না।
- Python, JavaScript, Bash-এর মতো ভাষায় test শেষ হলে একটা নতুন গোপন চিহ্ন print হয়। উত্তর যদি `exit 0` দিয়ে test চলার আগেই বেরিয়ে যায়, চিহ্ন আসে না, তাই তা `fail`: এই ফাঁকি কখনো "ঠিক উত্তর" হিসেবে শেখানো হয় না।
- খুব লম্বা prompt (মডেলের `max_model_len`-এ ধরে না) চালানো হয় না, "কাটা পড়েছে" হিসেবে গোনা হয়।

### `dpo`: জোড়া দিয়ে শেখা

- একই সমস্যার একটা পাস করা উত্তর (chosen) আর একটা ফেল করা উত্তর (rejected) মিলে এক জোড়া। rejected হতে পারে শুধু `fail`, `timeout` বা `no_code`। `error` আর `unsupported` কখনো না, কারণ ওগুলো উত্তরের দোষ না।
- যে সমস্যার সব উত্তর পাস বা সব ফেল, তা থেকে জোড়া হয় না। একই লেখা দুই দিকে থাকলে বাদ। জোড়ার হিসাব `dpo/pairs_report.md`-এ।
- SFT adapter-টাই আরও ট্রেন হয়। তুলনার জন্য TRL ওই adapter-এর একটা জমানো কপি রাখে, তাই base মডেল RAM-এ একবারই থাকে।
- ফলাফল `dpo/adapter`: base-এর ওপর পুরো adapter (SFT + DPO একসাথে)। `export` এটাই নেবে।

### মাঝপথে থেমে গেলে

- `problems`, `sample`, `execute`: একই command আবার চালান। যা লেখা হয়ে গেছে তা আবার হয় না, id দুবার আসে না।
- `dpo`: `--resume` দিয়ে চালান, শেষ checkpoint থেকে চলবে। `--resume` ছাড়া পুরনো checkpoint থাকলে থেমে যায়, যাতে ভুল করে পুরনো রান মুছে না যায়।

### সৎভাবে বলা

এই তিনটা ধাপ এখনো আসল GPU-তে চালানো হয়নি। test চলে ছোট random মডেল দিয়ে CPU-তে, আর ১৭টা ভাষার আসল image দিয়ে test GitHub Actions-এ চলবে। আসল রানে কত জোড়া হয় আর score কত বাড়ে, তা `eval` ধাপ মাপবে (নিচে)।

## মূল্যায়ন আর release gate (`eval`)

```bash
python -m finetune eval --config finetune/configs/spark.yaml
```

তিনটা মডেল (base, `sft/adapter`, `dpo/adapter`) একই প্রশ্নে greedy উত্তর দেয় (temperature 0, একটা উত্তর = pass@1)। adapter না থাকলে সেই মডেল বাদ পড়ে; শেষ মডেল DPO, না থাকলে SFT। কিছুই না থাকলে "run the sft stage first"।

### কী মাপা হয়

- **HumanEval+ আর MBPP+** (Python): উত্তর + benchmark-এর নিজের test, sandbox-এ চলে।
- **MultiPL-E** (১৮টা ভাষায় HumanEval আর MBPP): উত্তর থেকে benchmark যেমন চায় তেমন পুরো প্রোগ্রাম (`prompt + উত্তর + test`) বানিয়ে চালানো হয়। Lua, D, Racket, Scala-র runner নেই, তাই report-এ "not measured"।
- **বাংলা প্রশ্নের সেট** (`finetune/eval/bangla_set.jsonl`, ১০০টা): কোড লেখা, ব্যাখ্যা আর error বোঝা। উত্তর বাংলায় কি না দেখা হয়, আর লেখার প্রশ্নে কোড test-সহ চলে। **এটা প্রথম খসড়া**: নিজে পড়ে দেখুন, ভুল বা অস্বাভাবিক প্রশ্ন ঠিক করুন।
- **held-out loss**: `data/val.jsonl`-এ প্রতি ভাষায়, শুধু উত্তরের token-এ।

score গুলো base, SFT আর DPO-কে **একে অপরের সাথে তুলনা করার জন্য**। chat উত্তর থেকে প্রোগ্রাম বানানোর নিয়ম আমাদের নিজের, তাই সংখ্যা public leaderboard-এর সাথে হুবহু মিলবে না।

### release gate (`eval.gate`)

শুধু সেই সারিগুলো গোনা হয় যেগুলো base আর শেষ মডেল দুটোতেই মাপা হয়েছে (প্রতি benchmark × ভাষা, যেখানে অন্তত `min_problems`টা প্রশ্ন আছে, আর `bangla`)।

- benchmark সারিগুলোর গড় score base-এর চেয়ে `min_avg_gain`-এর (০) বেশি হতে হবে। `bangla` গড়ে নেই, কারণ base প্রায় ইংরেজিতে উত্তর দেয়, তাই বাংলার বড় লাফ code খারাপ হওয়া ঢেকে দিতে পারত।
- base যে benchmark সারিতে একটাও pass করেনি, সেটা গোনা হয় না (সম্ভবত সেই ভাষার image ভাঙা), report-এ সতর্কতা দেখায়।
- কোনো সারি (`bangla`-সহ) `max_drop_points`-এর (২ পয়েন্ট) বেশি নামতে পারবে না।
- `min_loss_rows`-এর (২০) বেশি val সারি আছে এমন কোনো ভাষার loss `max_loss_increase`-এর (০.০৫) বেশি বাড়তে পারবে না।

সংখ্যাগুলো প্রথম আসল রানের পর বদলানো যাবে। ফলাফল `eval/gate.json`-এ; `export` এটা মানে।

exit code: **0** gate pass, **3** gate fail (report তবু লেখা হয়), **1** error।

### আউটপুট (`runs/spark/eval/`)

- `report.md`: gate-এর রায় আর কারণ সবার আগে, তারপর প্রতি সারির score (base | sft | dpo | পার্থক্য), "not measured" তালিকা, loss টেবিল, বাংলা গণনা
- `scores.json`, `gate.json`, `loss.json`
- `<model>/answers.jsonl`, `results.jsonl`, `bangla.jsonl`: মাঝপথে থামলে একই command আবার চালান, শেষ হওয়া উত্তর আবার হয় না
- আবার train করলে (adapter বদলালে), বা base মডেল, system prompt, `max_tokens` বদলালে সেই মডেলের পুরনো উত্তর মুছে নতুন করে লেখানো হয়; কোনো প্রশ্ন বদলালে শুধু সেটা আবার। eval শুরুতেই পুরনো `gate.json` মোছে, আর `gate.json`-এ শেষ মডেলের `fingerprint` থাকে, যাতে export দেখে এই মডেলটাই মাপা হয়েছিল

### reference self-check

কোনো মডেল চালানোর আগে HumanEval+/MBPP+-এর নিজের সমাধান চালানো হয়। `reference_min_pass`-এর (৯৫%) কম pass করলে Python-এর harness বা image ভাঙা, তাই eval থেমে যায়। MultiPL-E-এর নিজের সমাধান নেই, তাই অন্য ভাষার image এভাবে যাচাই হয় না; সেখানে base কোনো সারিতে একটাও pass না করলে সারিটা gate-এ গোনা হয় না আর report-এ সতর্কতা আসে। সেই সতর্কতা দেখলে ভাষাটার image ঠিক করুন। sandbox-এর error (Docker সমস্যা) কখনো fail হিসেবে গোনা হয় না; পরের রানে আবার চলে।

জানা ঝুঁকি, প্রথম রানের আগে দেখুন:

- evalplus-এর test `numpy` চাইতে পারে, যা `python:3.12-slim`-এ নেই। self-check থেমে গেলে একই নামে numpy-সহ image বানান (sandbox `--pull never` দিয়ে local image-টাই নেয়):

  ```bash
  printf 'FROM python:3.12-slim\nRUN pip install --no-cache-dir numpy\n' | docker build -t python:3.12-slim -
  ```

- MultiPL-E-এর Perl test `Test::Deep` চায়, যা `perl:5.40-slim`-এ নেই:

  ```bash
  printf 'FROM perl:5.40-slim\nRUN cpanm -n Test::Deep\n' | docker build -t perl:5.40-slim -
  ```

- dataset-এর field নাম (`spark.yaml`-এ `# verify on huggingface.co`) আসল রানের আগে Hugging Face-এ মিলিয়ে নিন।

### সৎভাবে বলা

`eval` এখনো আসল GPU-তে চালানো হয়নি। test চলে ছোট random মডেল দিয়ে CPU-তে; `tests/finetune/test_full_run.py` data থেকে eval পর্যন্ত পুরো pipeline একবারে চালায়।

## Export আর Ollama

```bash
python -m finetune export --config finetune/configs/spark.yaml
```

- **gate না মানলে export নেই।** `eval/gate.json` না থাকলে, gate fail করলে, বা eval-এর পরে adapter (কিংবা system prompt, `eval.max_tokens`) বদলালে export থেমে যায়, exit 3। জোর করার (`--force`) উপায় ইচ্ছা করেই রাখা হয়নি: দুর্বল মডেল ছাড়তেই হলে config-এর `eval.gate` বদলে eval আবার চালান, তাতে সিদ্ধান্তটা রেকর্ডে থাকে।
- ধাপগুলো: শেষ adapter (dpo, না থাকলে sft) base-এর সাথে পূর্ণ precision-এ merge → llama.cpp দিয়ে GGUF → `Modelfile` (Qwen-এর ChatML template, `<|im_end|>` stop, Ilma-র system prompt) → এই মেশিনে `ollama` থাকলে `ollama create` আর একটা ছোট প্রশ্ন।
- **llama.cpp লাগে:** `export.llama_cpp_dir` বা `LLAMA_CPP_DIR` (Dockerfile-এ আগে থেকেই `/opt/llama.cpp`)। নিজে বসালে:

  ```bash
  git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
  cmake -B build && cmake --build build --target llama-quantize -j
  pip install ./gguf-py sentencepiece protobuf
  ```

- **quant:** Spark (1.5B) `Q8_0` (প্রায় ১.৬ GB, মান প্রায় অক্ষত); Flow (7B) `Q4_K_M` (প্রায় ৪.৭ GB)। `Q8_0`, `F16`, `BF16` সরাসরি হয়; বাকিগুলো আগে F16, তারপর `llama-quantize` (F16 ফাইল পরে মুছে যায়)।
- **ফলাফল** `<work_dir>/export/`-এ: `ilma-spark-1.0-q8_0.gguf`, `Modelfile`, `report.md` (gate-এর সারাংশ, sha256, VPS-এর ধাপ), `export.json`।
- মাঝপথে থামলে আবার চালান: শেষ হওয়া ধাপ বাদ যায়। adapter, quant বা মডেলের নাম বদলালে export ফোল্ডার খালি করে নতুন করে শুরু হয়।
- `ollama` না থাকলে ভুল নয়: GGUF আর Modelfile হয়, report-এ `ollama create` command থাকে।

**VPS-এ নেওয়া:** VPS-এ Ollama চলে docker compose-এর `ollama` container-এ, তাই মডেল বানাতে হবে সেই container-এর ভেতরে। GGUF আর `Modelfile` VPS-এ এক ফোল্ডারে কপি করুন, তারপর repo-র ফোল্ডার থেকে:

```bash
docker compose cp <ফোল্ডার> ollama:/tmp/ilma
```

```bash
docker compose exec ollama ollama create ilma-spark:1.0 -f /tmp/ilma/Modelfile
```

তারপর `.env`-এ `SPARK_BASE=ilma-spark:1.0` বসিয়ে `docker compose up -d`। (`export/report.md`-এ এই ধাপগুলো মডেলের নামসহ লেখা থাকে।) server নিজের system prompt পাঠায়, তাই Modelfile-এর `SYSTEM` শুধু সরাসরি `ollama run`-এর জন্য।

## GPU মেশিনে পুরো রান

**টাকা খরচ হয়: GPU ভাড়া করার আগে নিজে সিদ্ধান্ত নিন।** Claude আপনার অনুমতি ছাড়া কোনো GPU ভাড়া করবে না।

- **একটা GPU VM লাগবে, container pod না।** `problems`, `execute`, `eval` Docker sandbox-এ কোড চালায়; RunPod-এর মতো container pod-এ Docker daemon থাকে না। এমন VM নিন যাতে NVIDIA driver, Docker আর NVIDIA Container Toolkit আছে (Spark-এর জন্য ২৪ GB GPU যথেষ্ট)।
- VM-এ repo clone করে মূল ফোল্ডার থেকে:

  ```bash
  docker build -f training/finetune/Dockerfile --build-arg LLAMA_CPP_REF=<llama.cpp release tag> -t ilma-train .
  ```

  ```bash
  docker run --gpus all --rm -it -v /var/run/docker.sock:/var/run/docker.sock -v "$PWD:$PWD" -w "$PWD/training" -e TMPDIR="$PWD/.tmp" -e HF_TOKEN ilma-train bash -c 'mkdir -p "$TMPDIR" && bash finetune/run_all.sh finetune/configs/spark.yaml'
  ```

  `LLAMA_CPP_REF`-এ [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) থেকে একটা tag দিন (যেমন `b5000`)। image বানানোর সময়েই convert script আর `llama-quantize` যাচাই হয়।

  repo ভেতরে-বাইরে একই path-এ mount হয়, আর `TMPDIR` তার ভেতরে, কারণ sandbox container চলে host-এর Docker-এ আর `/src` mount host-এর path চায়।
- `HF_TOKEN` শুধু environment-এ দিন (`export HF_TOKEN=...` তারপর `-e HF_TOKEN`); কোনো ফাইলে লিখবেন না। script এটা কখনো ছাপায় না।
- `run_all.sh` সব ধাপ ক্রমে চালায়, sft আর dpo `--resume` সহ। প্রথমে সব ভাষার Docker image নামায়, আর python image-এ numpy, perl image-এ Test::Deep বসিয়ে একই নামে আবার বানায় (`SKIP_IMAGES=1` দিলে বাদ)।
- প্রতিটা ধাপের log `<work_dir>/logs/<ধাপ>.log`-এ। কোনো ধাপ ভাঙলে ধাপের নাম আর log বলে থামে; ঠিক করে `FROM=<ধাপ>` দিয়ে আবার চালান। `TO=eval` দিলে export বাদ।
- eval-এর gate fail করলে export-এর আগেই exit 3, `eval/report.md` দেখুন।

## Kaggle-এ ফ্রি রান

টাকা ছাড়া চালাতে [finetune/kaggle/ilma_kaggle.ipynb](kaggle/ilma_kaggle.ipynb) আর `configs/kaggle.yaml`। Kaggle সপ্তাহে প্রায় ৩০ ঘণ্টা ফ্রি GPU দেয় (২টা T4, প্রতিটা ১৬ GB)।

1. kaggle.com-এ **Create → New Notebook → File → Import Notebook** দিয়ে `ilma_kaggle.ipynb` তুলুন (GitHub link দিয়েও হয়)।
2. notebook-এর প্রথম লেখায় যা বলা আছে: ফোন verify, **GPU T4 x2**, **Internet On**, **Secrets**-এ `HF_TOKEN`।
3. চার ভাগে চালান, প্রতিবার **Save Version → Save & Run All**:
   - `PART = 1`: data → bangla (বাংলা, Banglish আর হিন্দি উদাহরণ লেখানো)
   - `PART = 2`: sft (আগের version Add Input-এ)
   - `PART = 3`: problems → sample → execute → dpo (আগের version Add Input-এ)
   - `PART = 4`: eval → export (আগের version Add Input-এ, `LLAMA_CPP_REF`-এ llama.cpp-র tag)
4. শেষে Output-এর `ilma-run/export` থেকে `.gguf` আর `Modelfile` নামিয়ে নিজের PC-তে `ollama create ilma-spark:1.0 -f Modelfile`।

### কোন ভাষায় কত উদাহরণ (`bangla.languages`)

`bangla` ধাপ SFT উদাহরণের একটা অংশের প্রশ্ন আর ব্যাখ্যা অন্য ভাষায় নতুন করে লেখায়, কোড হুবহু রেখে।
kaggle.yaml-এ: `bn: 0.08` (বাংলা লিপি), `banglish: 0.08` (বাংলা কথা ইংরেজি অক্ষরে), `hi: 0.03` (হিন্দি)।
প্রতিটা উদাহরণ একটাই ভাষায়; id-র শেষে `#bn`, `#bl` বা `#hi`। যাচাই:
- bn আর hi: কোড বাদে লেখার অন্তত `min_bangla_ratio` ভাগ অক্ষর সেই লিপির।
- banglish: বাংলা বা দেবনাগরী লিপি প্রায় নেই, আর পরিচিত Banglish শব্দ (ami, kore, ache, hobe, theke…) অন্তত ২টা ও শব্দের ১৫%।

`languages` না দিলে আগের মতো শুধু বাংলা, `share` দিয়ে। `bangla/review.md`-তে প্রতিটা ভাষার নমুনা পড়ে দেখুন।
eval-এর gate এখনো শুধু বাংলা লিপির প্রশ্ন দিয়ে মেলায়; Banglish আর হিন্দির আলাদা পরীক্ষা পরে।

spark.yaml-এর তুলনায় যা কম:
- ডেটা কম (প্রতি dataset `max_rows`), sft ১ epoch, `max_length` 2048: পুরো spark রানের চেয়ে কম শিখবে।
- T4-এ bf16 নেই, তাই `fp16: true` (sft আর dpo-তে `bf16: false, fp16: true`)।
- বাংলা অনুবাদ আর সমস্যা বানানোয় 32B-র জায়গায় 7B: বাংলার মান একটু কম, `bangla/review.md` পড়ে দেখুন।
- Docker নেই, তাই sandbox `local`: কোড চলে Kaggle-এর নিজের ফেলে-দেওয়া container-এ। নেটওয়ার্ক বন্ধ করা না গেলে (`unshare` না থাকলে) log-এ সতর্কতা আসে। token, key, password-এর environment variable চালানো কোড দেখতে পায় না।
- ভাষা কম: python, c, c++, javascript, java, go, ruby, php, perl, shell (TypeScript, C#, Rust, Swift, Dart, R, Julia বাদ)।
- T4-এ vLLM-এর LoRA কাজ না করলে (sample বা eval-এর log-এ দেখা যাবে) সেই ধাপের config-এ `engine: hf` দিয়ে আবার চালান।

## Google Colab-এ ফ্রি রান

Kaggle না চললে [finetune/colab/ilma_colab.ipynb](colab/ilma_colab.ipynb) আর `configs/colab.yaml`। সরাসরি খুলতে:

```
https://colab.research.google.com/github/said9153/ilma-Ai/blob/claude/vigilant-heisenberg-ykjtir/training/finetune/colab/ilma_colab.ipynb
```

- **Runtime → Change runtime type → T4 GPU**, বাঁদিকের 🔑 Secrets-এ `HF_TOKEN` (Notebook access চালু)।
- `PART` 1, 2, 3 বসিয়ে প্রতিবার **Runtime → Run all**। Google Drive-এর অনুমতি দিন; কাজ থাকে `MyDrive/ilma-run`-এ (১০ GB খালি রাখুন)।
- tab খোলা রাখতে হয়। কেটে গেলে Reconnect করে আবার Run all: শেষ হওয়া ধাপ (`colab_done.txt`) বাদ যায়, sft/dpo checkpoint থেকে চলে।
- Kaggle-এর সাথে পার্থক্য: GPU একটা, তাই সাহায্যকারী মডেল `Qwen2.5-Coder-7B-Instruct-AWQ` (৪-bit); sandbox workers 2। বাকি সীমা Kaggle-এর মতোই।
- ফ্রি Colab-এ দিনে GPU সময় সীমিত, আর কখন কাটবে বলা যায় না; সময় শেষ হলে পরদিন একই `PART` আবার চালান।

## নিজের PC-তে (GPU ছাড়া) ছোট রান

GPU না থাকলে শেখার জন্য `configs/laptop.yaml`: সবচেয়ে ছোট মডেল (Qwen2.5-Coder-0.5B), প্রায় ১৮০০ উদাহরণ, শুধু CPU। বাংলা অনুবাদ আর DPO বাদ (তাদের বড় মডেল CPU-তে চলে না), eval শুধু Python-এ ৪০টা করে প্রশ্নে। মান বেশি বাড়বে না; পুরো pipeline নিজের চোখে দেখা আর একটা ছোট `ilma-laptop:0.1` বানানো এর উদ্দেশ্য।

```bash
cd ~/ilma-Ai/training && python3 -m venv .venv && . .venv/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r finetune/requirements.txt "transformers>=5.0" "trl>=1.20" "peft>=0.22" accelerate datasets
```

```bash
export HF_TOKEN=আপনার-token
```

```bash
ILMA_UNSAFE_LOCAL_SANDBOX=1 SKIP_IMAGES=1 ONLY="data sft eval" bash finetune/run_all.sh finetune/configs/laptop.yaml
```

- সময়: ৮ GB RAM-এর সাধারণ laptop-এ sft কয়েক ঘণ্টা, eval এক-দুই ঘণ্টা। PC বন্ধ করলে আবার একই command: sft শেষ checkpoint থেকে চলে (`FROM=sft` দিলে data আবার হয় না)।
- `ONLY` দিয়ে শুধু বাছাই করা ধাপ চলে; ক্রম সবসময় pipeline-এর।
- eval-এর gate পাস করলে export: llama.cpp নামিয়ে (`git clone --depth 1 -b <tag> https://github.com/ggml-org/llama.cpp ~/llama.cpp && pip install ~/llama.cpp/gguf-py sentencepiece protobuf`), তারপর `LLAMA_CPP_DIR=~/llama.cpp ONLY=export bash finetune/run_all.sh finetune/configs/laptop.yaml`। PC-তে ollama থাকলে `ilma-laptop:0.1` নিজেই তৈরি হয়।
- sandbox `local`: model-এর লেখা Python কোড আপনার PC-তেই চলে (নেটওয়ার্ক বন্ধ করে, token লুকিয়ে)। শুধু নিজের train করা মডেলের জন্য।

## Test

GPU বা ইন্টারনেট ছাড়াই চলে:

```bash
python -m pytest -q
```

শুধু `requirements.txt` install থাকলে SFT-এর test গুলো skip হয়। sandbox-এর local test চালাতে `ILMA_UNSAFE_LOCAL_SANDBOX=1` দিন। আসল Docker test চালাতে image নামিয়ে `ILMA_DOCKER_TESTS=1` দিন। সব test চালাতে আগে `pip install -r finetune/requirements-train.txt` করুন।
