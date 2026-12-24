# Ilma AI Training: Mini GPT

নিজের হাতে, শূন্য থেকে বানানো coding + chat AI। কোনো বাইরের API নেই।

## এখন কী আছে (ধাপ ১: Mini GPT)

| ফাইল | কাজ |
|---|---|
| `ilma_mini_gpt.py` | শূন্য থেকে লেখা GPT মডেল: tokenizer, attention, transformer, training, generation। সব লাইনে বাংলায় ব্যাখ্যা |
| `prepare_data.py` | আপনার PC-র Python Standard Library থেকে আসল কোড `data/stdlib/`-এ কপি করে |
| `data/sample_bangla.txt` | ছোট বাংলা প্রশ্ন-উত্তর নমুনা |

## চালানোর নিয়ম

০. Repo ডাউনলোড করুন:

```bash
git clone https://github.com/said9153/ilma-Ai.git
```

```bash
cd ilma-Ai/training
```

১. PyTorch install করুন:

```bash
pip install -r requirements.txt
```

২. ট্রেনিং ডেটা জোগাড় করুন:

```bash
python prepare_data.py
```

৩. ট্রেন করুন:

```bash
python ilma_mini_gpt.py train
```

দুর্বল PC হলে `--small` যোগ করুন, আর কম সময়ে দেখতে চাইলে `--iters 500`।

৪. Ilma AI-কে দিয়ে লেখান:

```bash
python ilma_mini_gpt.py generate --prompt "def "
```

## কী আশা করবেন

এটা শেখার মডেল (প্রায় ৮ লাখ parameter)। Claude-এর মতো বড় মডেলে শত শত বিলিয়ন parameter থাকে।

CPU-তে ১৫০০ ধাপ (প্রায় ৬ মিনিট) ট্রেন করার পর ফলাফল:

- **loss:** ৪.৯ থেকে নেমে ১.৭৫। যত কম, তত ভালো
- **যা শিখেছে:** Python-এর গঠন, যেমন `self.`, `if ... :`, `else:`, `return`, `class` আর indentation
- **যা শেখেনি:** কোডের অর্থ এখনো বোঝে না। সেটা বড় মডেল আর বেশি ডেটা লাগে

নিজে পরীক্ষা করে দেখুন:

- `IlmaConfig`-এ `n_layer`, `n_embd` বাড়ালে কী হয়
- `data/` ফোল্ডারে নিজের কোড বা বাংলা লেখা রাখলে কী শেখে
- `--temperature 0.3` বনাম `1.2` দিলে লেখা কীভাবে বদলায়

## রোডম্যাপ

- [x] **ধাপ ১:** শূন্য থেকে Mini GPT (এই ফোল্ডার)
- [ ] **ধাপ ২:** BPE tokenizer, যাতে শব্দের টুকরো দিয়ে কাজ হয়, অক্ষর দিয়ে না
- [ ] **ধাপ ৩:** Open-source base model (Qwen2.5-Coder / DeepSeek-Coder) নিজের PC-তে চালানো
- [x] **ধাপ ৪:** কোড আর বহুভাষার ডেটা জোগাড় ও পরিষ্কার করা ([finetune/README.md](finetune/README.md))
- [ ] **ধাপ ৫:** LoRA দিয়ে fine-tune করে Ilma AI-এর পরিচয় তৈরি (কোড তৈরি, GPU-তে আসল রান বাকি: [finetune/README.md](finetune/README.md))
- [ ] **ধাপ ৬:** Ilma AI Think, মানে reasoning আর RL (কোড চালিয়ে reward)। কোড চালানোর sandbox (`execute`), test-সহ সমস্যা (`problems`), নমুনা (`sample`), DPO, মূল্যায়ন (`eval`, release gate-সহ), Ollama-য় export (`export`) আর GPU মেশিনে এক command-এ পুরো রান (`run_all.sh`, Dockerfile)-এর কোড লেখা হয়েছে; আসল GPU-তে চালানো এখনো বাকি: [finetune/README.md](finetune/README.md)
- [ ] **ধাপ ৭:** Ilma AI Memory, মানে RAG আর vector database
- [ ] **ধাপ ৮:** Ilma AI Fix, মানে কোড চালানো আর error ঠিক করার agent
- [ ] **ধাপ ৯:** Ilma Chat, মানে ওয়েব ইন্টারফেস
