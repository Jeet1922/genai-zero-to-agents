"""Offline tests use a tiny randomly initialized model; the real model is an integration test."""

from types import ModuleType

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=50, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    )
    return model.eval()


def test_greedy_loop_matches_generate(lesson, tiny_model):
    m = lesson("main.py")
    ids = torch.tensor([[1, 5, 7, 2]])
    mine = m.greedy_generate(tiny_model, ids, 10)
    library = tiny_model.generate(ids, max_new_tokens=10, do_sample=False, pad_token_id=0)
    assert torch.equal(mine, library)


@pytest.mark.integration
def test_real_model_runs(lesson, capsys):
    lesson("main.py").main()
    assert "tokens/s" in capsys.readouterr().out


def test_chatml(exercises: ModuleType):
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    assert exercises.chatml(msgs) == (
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    )
    assert exercises.chatml(msgs, add_generation_prompt=False).endswith("Hi<|im_end|>\n")


def test_top_k_tokens(exercises: ModuleType):
    probs = {" is": 0.4, " was": 0.2, " has": 0.2, " will": 0.1}
    assert exercises.top_k_tokens(probs, 3) == [(" is", 0.4), (" has", 0.2), (" was", 0.2)]


def test_greedy_decode(exercises: ModuleType):
    script = {
        "Your": {" refund": 0.7, " order": 0.3},
        " refund": {" is": 0.9, "<eos>": 0.1},
        " is": {" ready": 0.6, "<eos>": 0.4},
        " ready": {"<eos>": 1.0},
    }

    def next_probs(tokens: list[str]) -> dict[str, float]:
        return script[tokens[-1]]

    assert exercises.greedy_decode(next_probs, ["Your"], 10) == [
        " refund",
        " is",
        " ready",
        "<eos>",
    ]
    assert exercises.greedy_decode(next_probs, ["Your"], 2) == [" refund", " is"]
