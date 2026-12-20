import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import CharTokenizer, get_batch, split_data  # noqa: E402
from model import BigramLanguageModel, GPT, GPTConfig, Head  # noqa: E402
import train as train_mod  # noqa: E402
import generate as gen_mod  # noqa: E402

TEXT = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\n" * 40)


def tiny_cfg(vocab=20, **kw):
    d = dict(vocab_size=vocab, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    d.update(kw)
    return GPTConfig(**d)


# ---- data ----
def test_tokenizer_roundtrip():
    t = CharTokenizer(TEXT)
    assert t.decode(t.encode("hear me")) == "hear me"
    assert t.vocab_size == len(set(TEXT))


def test_tokenizer_errors():
    with pytest.raises(ValueError):
        CharTokenizer("")
    with pytest.raises(ValueError):
        CharTokenizer("abc").encode("z")


def test_split_and_batch_shift():
    data = torch.arange(1000)
    tr, va = split_data(data)
    assert len(tr) == 900 and len(va) == 100
    x, y = get_batch(tr, 4, 8)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])           # y is x shifted by one
    assert torch.equal(y, x + 1)                      # data is arange


def test_batch_too_short():
    with pytest.raises(ValueError):
        get_batch(torch.arange(5), 2, 8)


# ---- model ----
def test_config_validation():
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=10, n_embd=30, n_head=4)


def test_initial_loss_is_ln_vocab():
    torch.manual_seed(0)
    m = GPT(tiny_cfg(vocab=65, n_embd=64))
    x = torch.randint(65, (8, 16)); y = torch.randint(65, (8, 16))
    _, loss = m(x, y)
    assert abs(loss.item() - math.log(65)) < 0.15     # uniform prediction at init


def test_output_shapes_and_no_loss_without_targets():
    m = GPT(tiny_cfg())
    logits, loss = m(torch.randint(20, (3, 10)))
    assert logits.shape == (3, 10, 20) and loss is None


def test_causality():
    """Changing future tokens must not change earlier logits."""
    torch.manual_seed(0)
    m = GPT(tiny_cfg()).eval()
    a = torch.randint(20, (1, 12))
    b = a.clone(); b[0, 8:] = (b[0, 8:] + 1) % 20
    la, _ = m(a); lb, _ = m(b)
    assert torch.allclose(la[:, :8], lb[:, :8], atol=1e-5)
    assert not torch.allclose(la[:, 8:], lb[:, 8:], atol=1e-5)


def test_head_matches_torch_sdpa():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    h = Head(cfg, 8).eval()
    x = torch.randn(2, 10, cfg.n_embd)
    ref = F.scaled_dot_product_attention(h.query(x), h.key(x), h.value(x), is_causal=True)
    assert torch.allclose(h(x), ref, atol=1e-5)


def test_rejects_too_long_sequence():
    m = GPT(tiny_cfg())
    with pytest.raises(ValueError):
        m(torch.randint(20, (1, 17)))


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    m = GPT(tiny_cfg(vocab=12))
    x = torch.randint(12, (4, 16)); y = torch.randint(12, (4, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = m(x, y)[1].item()
    for _ in range(150):
        _, loss = m(x, y); opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < first * 0.3


def test_generate_crops_context_and_extends():
    m = GPT(tiny_cfg())
    out = m.generate(torch.zeros((1, 1), dtype=torch.long), 40)   # 41 > block_size 16
    assert out.shape == (1, 41)
    assert m.training is True                                      # mode restored
    assert out.max() < 20


def test_generate_bad_temperature():
    with pytest.raises(ValueError):
        GPT(tiny_cfg()).generate(torch.zeros((1, 1), dtype=torch.long), 2, temperature=0)


def test_bigram_baseline():
    m = BigramLanguageModel(10)
    x = torch.randint(10, (2, 5))
    logits, loss = m(x, x)
    assert logits.shape == (2, 5, 10) and loss.item() > 0
    assert m.generate(torch.zeros((1, 1), dtype=torch.long), 7).shape == (1, 8)


# ---- training / generate CLIs (end-to-end smoke) ----
def test_estimate_loss_and_pick_device():
    m = GPT(tiny_cfg())
    data = torch.randint(20, (500,))
    out = train_mod.estimate_loss(m, {"train": data, "val": data}, 4, 16, "cpu", eval_iters=3)
    assert set(out) == {"train", "val"} and all(v > 0 for v in out.values())
    assert train_mod.pick_device() in {"cpu", "cuda", "mps"}


@pytest.mark.parametrize("preset", ["bigram", "small"])
def test_train_and_generate_end_to_end(tmp_path, preset, capsys):
    data = tmp_path / "t.txt"; data.write_text(TEXT)
    ck = tmp_path / "ck.pt"
    train_mod.PRESETS["small"].update(n_embd=32, n_head=4, n_layer=1, block_size=16, batch_size=4, eval_interval=5)
    train_mod.main(["--preset", preset, "--data", str(data), "--max-iters", "10", "--device", "cpu",
                    "--out", str(ck), "--sample-tokens", "20"])
    assert ck.exists() and "step    10" in capsys.readouterr().out
    gen_mod.main(["--ckpt", str(ck), "--tokens", "15", "--prompt", "First"])
    assert capsys.readouterr().out.startswith("First")
