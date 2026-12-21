# Ilma AI Fine-tune Pipeline

Ilma-র নিজের code মডেল বানানোর pipeline। পুরো পরিকল্পনা আছে [design document](../../docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md)-এ।

| ধাপ | কাজ | অবস্থা |
|---|---|---|
| `data` | ডেটা নামানো, পরিষ্কার করা, ভাষা অনুযায়ী মেশানো | ✅ তৈরি |
| `sft` | LoRA দিয়ে instruction training | এখনো না |
| `sample`, `execute`, `dpo` | কোড চালিয়ে শেখানো | এখনো না |
| `eval` | base মডেলের সাথে score তুলনা | এখনো না |
| `export` | Ollama মডেল (`ilma-spark:1.0`) | এখনো না |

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

## Test

GPU বা ইন্টারনেট ছাড়াই চলে:

```bash
python -m pytest -q
```
