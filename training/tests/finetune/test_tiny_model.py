import pytest

pytest.importorskip("trl")

import torch  # noqa: E402

from finetune.tiny_model import TINY, build_tiny  # noqa: E402


def test_name():
    assert TINY == "tiny-random"


def test_template_matches_qwen_layout():
    _, tok = build_tiny()
    text = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    assert text == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_bangla_round_trips():
    _, tok = build_tiny()
    assert tok.decode(tok.encode("আমি কোড লিখি")) == "আমি কোড লিখি"


def test_same_seed_same_weights():
    a, _ = build_tiny(1)
    b, _ = build_tiny(1)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_forward_pass_shapes():
    model, tok = build_tiny()
    ids = torch.tensor([tok.encode("def add(a, b): return a + b")])
    assert model(ids).logits.shape == (1, ids.shape[1], len(tok))
