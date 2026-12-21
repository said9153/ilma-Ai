"""
Ilma AI — Mini GPT (শূন্য থেকে লেখা)
==========================================

এটা Ilma AI-এর প্রথম ধাপ: একটা ছোট GPT মডেল, যেটা পুরোপুরি
নিজে লেখা। কোনো API নেই, কোনো pretrained মডেল নেই।

এখান থেকে আপনি শিখবেন:
  1. Tokenizer  — লেখাকে সংখ্যায় রূপান্তর
  2. Embedding  — প্রতিটা সংখ্যাকে একটা vector (অর্থ) দেওয়া
  3. Attention  — মডেল কীভাবে আগের লেখার দিকে "তাকায়"
  4. Transformer block — GPT-এর মূল ইট
  5. Training   — মডেল কীভাবে ভুল থেকে শেখে
  6. Generation — মডেল কীভাবে নতুন লেখা তৈরি করে

ব্যবহার:
  python ilma_mini_gpt.py train            # ট্রেন করো
  python ilma_mini_gpt.py generate         # লেখা তৈরি করো
  python ilma_mini_gpt.py generate --prompt "def "

ট্রেনিং ডেটা: data/ ফোল্ডারের সব .txt আর .py ফাইল।
"""

import argparse
import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# এই ফাইল যে ফোল্ডারে আছে, সব path সেখান থেকে হিসাব হবে
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "ilma_mini.pt"


# ---------------------------------------------------------------------------
# ১. সেটিংস (Config)
# ---------------------------------------------------------------------------
@dataclass
class IlmaConfig:
    # --- মডেলের আকার ---
    block_size: int = 128   # মডেল একবারে কতগুলো অক্ষর মনে রাখতে পারে (context)
    n_embd: int = 128       # প্রতিটা অক্ষরের vector কত বড়
    n_head: int = 4         # attention-এ কয়টা "মাথা" একসাথে দেখবে
    n_layer: int = 4        # কয়টা transformer block একটার ওপর আরেকটা
    dropout: float = 0.1    # overfitting কমাতে কিছু নিউরন মাঝে মাঝে বন্ধ রাখা

    # --- ট্রেনিং ---
    batch_size: int = 32    # একবারে কয়টা উদাহরণ দেখবে
    max_iters: int = 3000   # মোট কতবার শিখবে
    learning_rate: float = 3e-4
    eval_interval: int = 250  # কতক্ষণ পরপর অগ্রগতি দেখাবে
    eval_iters: int = 50

    vocab_size: int = 0     # ডেটা দেখে পরে ঠিক হবে


# ---------------------------------------------------------------------------
# ২. Tokenizer — লেখা ↔ সংখ্যা
# ---------------------------------------------------------------------------
class CharTokenizer:
    """
    সবচেয়ে সহজ tokenizer: প্রতিটা অক্ষর (character) একটা token।
    বাংলা, ইংরেজি, কোড — সব অক্ষরই চলবে, কারণ Python string হলো Unicode।

    বড় AI-গুলো (GPT, Claude) BPE tokenizer ব্যবহার করে, যেখানে একটা
    token প্রায়ই একটা শব্দের অংশ। সেটা আমরা পরের ধাপে শিখব।
    """

    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # অক্ষর → সংখ্যা
        self.itos = {i: ch for i, ch in enumerate(self.chars)}  # সংখ্যা → অক্ষর

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        # অচেনা অক্ষর বাদ দেওয়া হয়, যাতে প্রোগ্রাম crash না করে
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


# ---------------------------------------------------------------------------
# ৩. Self-Attention — GPT-এর "মস্তিষ্ক"
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """
    প্রতিটা অক্ষর আগের সব অক্ষরের দিকে তাকিয়ে ঠিক করে কোনটা গুরুত্বপূর্ণ।

    তিনটা জিনিস তৈরি হয়:
      Query (Q) — "আমি কী খুঁজছি?"
      Key   (K) — "আমার কাছে কী আছে?"
      Value (V) — "আমি কী তথ্য দেব?"

    Q আর K মিলিয়ে score বের হয়, সেই score দিয়ে V-এর ওজন করা গড় নেওয়া হয়।
    "Causal" মানে ভবিষ্যতের অক্ষর দেখা নিষেধ — মডেল শুধু অতীত দেখে
    পরের অক্ষর অনুমান করে।
    """

    def __init__(self, cfg: IlmaConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd অবশ্যই n_head দিয়ে ভাগ যেতে হবে"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # একটা Linear layer দিয়েই Q, K, V তিনটা একসাথে বানানো (দ্রুত হয়)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # নিচের ত্রিভুজ mask: ১ মানে দেখা যাবে, ০ মানে ভবিষ্যৎ (দেখা নিষেধ)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape  # B=batch, T=কয়টা অক্ষর, C=vector-এর আকার

        q, k, v = self.qkv(x).split(C, dim=2)
        # প্রতিটা head আলাদা করে ভাগ করা: (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Attention score = Q·Kᵀ / √d  (√d দিয়ে ভাগ করলে সংখ্যা স্থির থাকে)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # ভবিষ্যতের জায়গাগুলো -∞ করে দেওয়া, যাতে softmax-এর পর ০ হয়
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)  # score → সম্ভাবনা (যোগফল ১)
        att = self.attn_drop(att)

        y = att @ v  # গুরুত্ব অনুযায়ী তথ্য মেশানো
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # সব head আবার জোড়া
        return self.resid_drop(self.proj(y))


# ---------------------------------------------------------------------------
# ৪. Feed-Forward — প্রতিটা অক্ষর নিজে নিজে "চিন্তা" করে
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, cfg: IlmaConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),  # বড় করা
            nn.GELU(),                               # non-linearity (বাঁক)
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),  # আবার ছোট করা
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# ৫. Transformer Block — Attention + Feed-Forward
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """
    প্রতিটা block-এ দুই ধাপ:
      ১. Attention   — অক্ষরগুলো একে অপরের সাথে কথা বলে
      ২. FeedForward — প্রতিটা অক্ষর যা শুনল তা নিয়ে ভাবে

    "x + ..." কে বলে residual connection — পুরনো তথ্য হারায় না,
    তাই অনেক layer গভীর হলেও মডেল ভালো শেখে।
    LayerNorm সংখ্যাগুলোকে স্থির রাখে।
    """

    def __init__(self, cfg: IlmaConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ff = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# ৬. পুরো Ilma AI GPT মডেল
# ---------------------------------------------------------------------------
class IlmaGPT(nn.Module):
    def __init__(self, cfg: IlmaConfig):
        super().__init__()
        self.cfg = cfg
        # token embedding: প্রতিটা অক্ষরের জন্য একটা শেখা vector
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # position embedding: অক্ষরটা কোন জায়গায় আছে সেটা বোঝানো
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # শেষ layer: vector → প্রতিটা অক্ষরের সম্ভাবনার score (logits)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # weight tying: input আর output একই টেবিল ব্যবহার করে (কম parameter)
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # ছোট random সংখ্যা দিয়ে শুরু — খুব বড় হলে ট্রেনিং ভেঙে যায়
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)

        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # অর্থ + অবস্থান
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy: সঠিক পরের অক্ষরকে মডেল কত কম সম্ভাবনা দিল = ভুলের মাপ
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):
        """
        একটা একটা করে নতুন অক্ষর তৈরি:
          ১. এখন পর্যন্ত লেখা মডেলকে দাও
          ২. পরের অক্ষরের সম্ভাবনা নাও
          ৩. সেখান থেকে একটা বেছে নাও, লেখার শেষে জুড়ে দাও
          ৪. আবার করো

        temperature কম (০.৩) = নিরাপদ, একঘেয়ে;  বেশি (১.২) = সৃজনশীল, এলোমেলো
        top_k = শুধু সেরা k-টা অক্ষরের মধ্যে থেকে বাছাই
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]  # context-এর বেশি হলে কেটে দাও
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)  # শুধু শেষ জায়গা
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# ---------------------------------------------------------------------------
# ৭. ডেটা লোড
# ---------------------------------------------------------------------------
def load_text():
    """data/ ফোল্ডারের সব .txt আর .py ফাইল পড়ে একসাথে জোড়া দেয়।"""
    files = sorted(list(DATA_DIR.glob("**/*.txt")) + list(DATA_DIR.glob("**/*.py")))
    if not files:
        raise SystemExit(
            f"কোনো ডেটা পাওয়া যায়নি! {DATA_DIR} ফোল্ডারে .txt বা .py ফাইল রাখুন।"
        )
    parts = []
    for f in files:
        parts.append(f.read_text(encoding="utf-8", errors="ignore"))
        print(f"  ডেটা: {f.relative_to(BASE_DIR)}")
    return "\n\n".join(parts)


def get_batch(data, cfg, device):
    """ডেটা থেকে random টুকরো নেওয়া। x = ইনপুট, y = একঘর পরের অক্ষর (উত্তর)।"""
    ix = torch.randint(len(data) - cfg.block_size - 1, (cfg.batch_size,))
    x = torch.stack([data[i:i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1:i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, device):
    """train আর val দুই ডেটাতে গড় loss। val loss কমলে বুঝবেন মডেল আসলেই শিখছে।"""
    model.eval()
    out = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def pick_device():
    if torch.cuda.is_available():
        return "cuda"   # NVIDIA GPU
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"    # Apple Silicon Mac
    return "cpu"


# ---------------------------------------------------------------------------
# ৮. ট্রেনিং
# ---------------------------------------------------------------------------
def train(args):
    torch.manual_seed(1337)
    device = pick_device()
    print(f"Ilma AI ট্রেনিং শুরু — device: {device}")

    text = load_text()
    tok = CharTokenizer(text)
    cfg = IlmaConfig(vocab_size=tok.vocab_size)
    if args.iters:
        cfg.max_iters = args.iters
    if args.small:
        # দুর্বল কম্পিউটারে দ্রুত পরীক্ষার জন্য
        cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.block_size = 2, 64, 4, 64

    data = torch.tensor(tok.encode(text), dtype=torch.long)
    if len(data) < cfg.block_size * 4:
        raise SystemExit("ডেটা খুব কম! data/ ফোল্ডারে আরও লেখা বা কোড যোগ করুন।")
    n = int(0.9 * len(data))  # ৯০% শেখার জন্য, ১০% পরীক্ষার জন্য
    train_data, val_data = data[:n], data[n:]
    if len(val_data) <= cfg.block_size + 1:
        val_data = train_data  # খুব ছোট ডেটায় আলাদা val রাখা যায় না

    print(f"মোট অক্ষর: {len(data):,}  |  আলাদা অক্ষর (vocab): {tok.vocab_size}")

    model = IlmaGPT(cfg).to(device)
    print(f"মডেলের parameter: {model.num_params():,}")

    # AdamW: সবচেয়ে জনপ্রিয় optimizer — প্রতিটা weight কতটা বদলাবে ঠিক করে
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    start = time.time()
    for it in range(cfg.max_iters + 1):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            print(f"ধাপ {it:5d} | train loss {losses['train']:.3f} | "
                  f"val loss {losses['val']:.3f} | {time.time() - start:.0f}s")
        if it == cfg.max_iters:
            break

        x, y = get_batch(train_data, cfg, device)
        _, loss = model(x, y)              # ১. অনুমান করো, ভুল মাপো
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                    # ২. কোন weight কতটা দায়ী বের করো
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # হঠাৎ লাফ ঠেকাও
        optimizer.step()                   # ৩. weight একটু ঠিক করো

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": asdict(cfg),
        "chars": tok.chars,
    }, CHECKPOINT_PATH)
    print(f"\nমডেল সেভ হয়েছে: {CHECKPOINT_PATH}")

    print("\n--- Ilma AI-এর প্রথম লেখা ---")
    print(sample(model, tok, device, prompt="def ", length=300))


# ---------------------------------------------------------------------------
# ৯. লেখা তৈরি (Generation)
# ---------------------------------------------------------------------------
def sample(model, tok, device, prompt, length, temperature=0.8, top_k=20):
    model.eval()
    ids = tok.encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, length, temperature=temperature, top_k=top_k)
    return tok.decode(out[0].tolist())


def generate(args):
    if not CHECKPOINT_PATH.exists():
        raise SystemExit("আগে ট্রেন করুন:  python ilma_mini_gpt.py train")
    device = pick_device()
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    cfg = IlmaConfig(**ckpt["config"])
    tok = CharTokenizer(ckpt["chars"])
    model = IlmaGPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(sample(model, tok, device, args.prompt, args.length, args.temperature))


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Ilma AI — Mini GPT")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="মডেল ট্রেন করো")
    t.add_argument("--iters", type=int, default=0, help="কতবার শিখবে (ডিফল্ট ৩০০০)")
    t.add_argument("--small", action="store_true", help="দুর্বল PC-র জন্য ছোট মডেল")

    g = sub.add_parser("generate", help="লেখা তৈরি করো")
    g.add_argument("--prompt", default="def ", help="শুরুর লেখা")
    g.add_argument("--length", type=int, default=500, help="কয়টা অক্ষর লিখবে")
    g.add_argument("--temperature", type=float, default=0.8)

    args = p.parse_args()
    train(args) if args.cmd == "train" else generate(args)


if __name__ == "__main__":
    main()
