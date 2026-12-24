# Multilang Spark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** `bangla` ধাপ bn, banglish, hi তিন ভাষায় লেখাবে; Kaggle notebook ৪ ভাগে।
**Architecture:** `BanglaConfig.languages` (dict lang→share); `check.py`-তে প্রতি ভাষার যাচাই; `stage.py`-তে প্রতি উদাহরণের ভাষা অনুযায়ী prompt, যাচাই, id।
**Tech Stack:** Python 3, pytest. **Spec:** docs/superpowers/specs/2026-12-24-ilma-multilang-spark-design.md

## Global Constraints
- languages ফাঁকা হলে আচরণ হুবহু আগের মতো (`[("bn", share)]`, একই rng নির্বাচন, `#bn`, `+bangla`)।
- ভাষার key শুধু `bn`, `banglish`, `hi`; প্রতিটা share [0,1], যোগফল ≤ 1।
- কোড ব্লক/inline code হুবহু (same_code) সব ভাষায়।

## Review Focus
- পুরোনো `bangla.jsonl` (শুধু `#bn`) থেকে resume — ফাঁকা languages-এ আগের কাজ আবার না করা।
- ইংরেজি উত্তরকে Banglish ভেবে রেখে দেওয়া (false positive)।
- বাংলা লিপির উত্তরকে Banglish ভেবে রাখা।
- share-এর যোগফল candidates-এর বেশি হলে crash না করা।

### Task 1: ভাষা যাচাই (check.py)
- Produces: `script_ratio(text, lo, hi) -> float`, `devanagari_ratio(text)`, `banglish_score(text) -> tuple[int, float]`, `is_language(text, lang, min_ratio) -> bool`.
- Tests (test_bangla_check.py): devanagari ratio; Banglish বাক্য পাস; ইংরেজি বাক্য ফেল; বাংলা লিপি banglish হিসেবে ফেল; is_language bn/hi/banglish।

### Task 2: config (config.py)
- `BanglaConfig.languages: dict[str, float] = {}`; ভুল key/share/যোগফল > 1 হলে ConfigError। Test: test_config বা test_bangla_stage-এ।

### Task 3: stage (stage.py)
- `PROMPTS[lang] = (question_prompt, answer_prompt)`; `QUESTION_PROMPT`/`REWRITE_PROMPT` = bn-এর (পুরোনো নাম থাকে)।
- নির্বাচন: `rng.sample(candidates, sum n_i)` তারপর ক্রমে ভাগ; resume (base id, lang) জোড়া দিয়ে।
- report-এ `by_language: dict[str, int]` (kept)।
- Tests: তিন ভাষা একসাথে (id/source/ভাষা আলাদা, উদাহরণ disjoint); banglish-এ ইংরেজি উত্তর → not_bangla; hi prompt-এ Devanagari নির্দেশ; resume তিন ভাষায়; পুরোনো সব test পাস।

### Task 4: Kaggle config + notebook + README
- kaggle.yaml-এ languages, system prompt-এ "same language and script"; notebook PARTS ৪ ভাগ, `PART == 4`-এ llama.cpp, শেষ বার্তায় VPS নয়; README Kaggle অংশ।
- Tests (test_kaggle.py): kaggle config-এ তিন ভাষা; notebook-এ ৪ ভাগ ও ভাগ ১-এর শেষ `bangla`।
