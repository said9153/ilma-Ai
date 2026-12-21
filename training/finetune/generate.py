"""চ্যাট মডেল দিয়ে লেখানো: GPU-তে vLLM, আর CPU/test-এর জন্য transformers।

ChatGenerate(conversations, n): প্রতিটা কথোপকথনের n-টা উত্তর; max_tokens-এ কাটা পড়লে সেই উত্তর None।
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

ChatGenerate = Callable[[list[list[dict]], int], list[list["str | None"]]]


def prompt_fits(tokenizer, conversation: list[dict], *, max_model_len: int, max_tokens: int) -> bool:
    """prompt আর পুরো উত্তর মিলে max_model_len-এ ধরে কি না। না ধরলে vLLM পুরো batch-এ error দেয়।"""
    ids = tokenizer.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return len(ids) + max_tokens <= max_model_len


def _chat_fitting(llm, tokenizer, conversations, params, lora, n: int, max_model_len: int,
                  max_tokens: int) -> list[list[str | None]]:
    # বেশি লম্বা prompt বাদ (উত্তর None, মানে "কাটা পড়েছে"), নইলে একটার জন্য পুরো chunk প্রতিবার আটকে যেত
    fits = [prompt_fits(tokenizer, c, max_model_len=max_model_len, max_tokens=max_tokens) for c in conversations]
    kept = [c for c, ok in zip(conversations, fits) if ok]
    outputs = iter(llm.chat(kept, params, lora_request=lora) if kept else [])
    results: list[list[str | None]] = []
    for ok in fits:
        if not ok:
            results.append([None] * n)
            continue
        o = next(outputs)
        results.append([None if c.finish_reason == "length" else c.text for c in o.outputs])
    return results


def vllm_multi(model: str, *, adapters: dict[str, Path | None], lora_rank: int, max_tokens: int,
               tensor_parallel_size: int, max_model_len: int, gpu_memory_utilization: float,
               seed: int) -> dict[str, ChatGenerate]:
    """একটা base মডেল GPU-তে, প্রতিটা নামের জন্য আলাদা LoRA (None মানে base নিজে)। greedy, n=1 (pass@1)।"""
    from vllm import LLM, SamplingParams

    kwargs = {"enable_lora": True, "max_lora_rank": lora_rank} if any(adapters.values()) else {}
    llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size, max_model_len=max_model_len,
              gpu_memory_utilization=gpu_memory_utilization, seed=seed, **kwargs)
    tokenizer = llm.get_tokenizer()
    requests = {}
    if any(adapters.values()):
        from vllm.lora.request import LoRARequest
        for idx, (name, path) in enumerate(((k, v) for k, v in adapters.items() if v), start=1):
            requests[name] = LoRARequest(f"ilma-{name}", idx, str(path))

    def make(name: str) -> ChatGenerate:
        lora = requests.get(name)

        def generate(conversations: list[list[dict]], n: int) -> list[list[str | None]]:
            params = SamplingParams(n=1, temperature=0, max_tokens=max_tokens, seed=seed)
            return _chat_fitting(llm, tokenizer, conversations, params, lora, 1, max_model_len, max_tokens)
        return generate

    return {name: make(name) for name in adapters}


def vllm_chat(model: str, *, adapter: Path | None, lora_rank: int, temperature: float, top_p: float,
              max_tokens: int, tensor_parallel_size: int, max_model_len: int, gpu_memory_utilization: float,
              seed: int) -> ChatGenerate:
    from vllm import LLM, SamplingParams

    kwargs = {}
    if adapter is not None:
        kwargs = {"enable_lora": True, "max_lora_rank": lora_rank}
    llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size, max_model_len=max_model_len,
              gpu_memory_utilization=gpu_memory_utilization, seed=seed, **kwargs)
    lora = None
    if adapter is not None:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("ilma", 1, str(adapter))

    tokenizer = llm.get_tokenizer()

    def generate(conversations: list[list[dict]], n: int) -> list[list[str | None]]:
        params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
        return _chat_fitting(llm, tokenizer, conversations, params, lora, n, max_model_len, max_tokens)

    return generate


def hf_chat(model: str, *, adapter: Path | None, temperature: float, top_p: float, max_tokens: int,
            seed: int) -> ChatGenerate:
    import os

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from finetune.tiny_model import TINY, build_tiny

    if model == TINY:
        lm, tok = build_tiny(seed)
    else:
        token = os.getenv("HF_TOKEN")  # শুধু environment থেকে
        tok = AutoTokenizer.from_pretrained(model, token=token)
        lm = AutoModelForCausalLM.from_pretrained(model, token=token,
                                                  dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        if torch.cuda.is_available():
            lm = lm.to("cuda")
    if adapter is not None:
        from peft import PeftModel
        lm = PeftModel.from_pretrained(lm, str(adapter))
    lm.eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    def generate(conversations: list[list[dict]], n: int) -> list[list[str | None]]:
        torch.manual_seed(seed)
        results = []
        for conv in conversations:
            ids = tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            ids = {k: v.to(lm.device) for k, v in ids.items()}
            sample = temperature > 0
            extra = {"temperature": temperature, "top_p": top_p} if sample else {}
            with torch.no_grad():
                out = lm.generate(**ids, do_sample=sample, max_new_tokens=max_tokens, num_return_sequences=n,
                                  pad_token_id=pad, eos_token_id=eos, **extra)
            start = ids["input_ids"].shape[1]
            replies = []
            for seq in out:
                new = seq[start:].tolist()
                while new and new[-1] == pad and pad != eos:
                    new.pop()
                finished = eos in new
                if finished:
                    new = new[:new.index(eos)]
                replies.append(tok.decode(new, skip_special_tokens=True) if finished or len(new) < max_tokens else None)
            results.append(replies)
        return results

    return generate
