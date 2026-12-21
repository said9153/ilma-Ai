"""CPU-তে test আর "ছোট পুরো রান"-এর জন্য একটা খুব ছোট random মডেল, ইন্টারনেট ছাড়াই।

config-এ base_model: tiny-random দিলে আসল মডেলের বদলে এটা ব্যবহার হয়। গঠন Qwen2-এর মতো,
chat template Qwen-এর মতো (<|im_start|>role ... <|im_end|>), তাই বাকি pipeline একই পথে চলে।
"""

from __future__ import annotations

TINY = "tiny-random"

_SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
_CORPUS = [
    "def add(a, b):\n    return a + b",
    "function add(a, b) { return a + b; }",
    "print('hello world')",
    "এই ফাংশন দুটো সংখ্যা যোগ করে। আমি কোড লিখি।",
    "system user assistant",
]


def build_tiny(seed: int = 0):
    """(model, tokenizer) ফেরত দেয়। একই seed মানে একই weight।"""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=_SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    raw.train_from_iterator(_CORPUS * 20, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>", chat_template=_TEMPLATE)

    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return Qwen2ForCausalLM(config), tok
