"""Train a character-level GPT (or the bigram baseline) on a text file.

Examples:
  python train.py --preset bigram
  python train.py --preset small        # minutes on an Apple-silicon / CPU laptop
  python train.py --preset video        # the lecture's 10.7M-param config (needs a GPU)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from data import CharTokenizer, get_batch, split_data
from model import BigramLanguageModel, GPT, GPTConfig

PRESETS = {
    # name: (model, batch, block, n_embd, n_head, n_layer, dropout, lr, iters)
    "bigram": dict(model="bigram", batch_size=32, block_size=8, lr=1e-2, max_iters=3000, eval_interval=500),
    "small": dict(model="gpt", batch_size=64, block_size=128, n_embd=192, n_head=6, n_layer=4,
                  dropout=0.1, lr=1e-3, max_iters=3000, eval_interval=250),
    "video": dict(model="gpt", batch_size=64, block_size=256, n_embd=384, n_head=6, n_layer=6,
                  dropout=0.2, lr=3e-4, max_iters=5000, eval_interval=500),
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def estimate_loss(model, splits, batch_size, block_size, device, eval_iters=100):
    """Average loss over many batches: single-batch loss is far too noisy."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.empty(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            losses[k] = model(x, y)[1].item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--data", default="input.txt")
    p.add_argument("--max-iters", type=int)
    p.add_argument("--device")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", default="checkpoint.pt")
    p.add_argument("--sample-tokens", type=int, default=500)
    a = p.parse_args(argv)

    cfg = dict(PRESETS[a.preset])
    if a.max_iters:
        cfg["max_iters"] = a.max_iters
    device = a.device or pick_device()
    torch.manual_seed(a.seed)

    text = Path(a.data).read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    train_data, val_data = split_data(data)
    splits = {"train": train_data, "val": val_data}

    if cfg["model"] == "bigram":
        model = BigramLanguageModel(tok.vocab_size)
        gcfg = None
    else:
        gcfg = GPTConfig(vocab_size=tok.vocab_size, block_size=cfg["block_size"], n_embd=cfg["n_embd"],
                         n_head=cfg["n_head"], n_layer=cfg["n_layer"], dropout=cfg["dropout"])
        model = GPT(gcfg)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} preset={a.preset} vocab={tok.vocab_size} params={n_params/1e6:.2f}M "
          f"train_tokens={len(train_data):,} val_tokens={len(val_data):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    bs, T = cfg["batch_size"], cfg["block_size"]
    t0 = time.time()
    for it in range(cfg["max_iters"] + 1):
        if it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]:
            l = estimate_loss(model, splits, bs, T, device)
            print(f"step {it:5d}: train {l['train']:.4f}  val {l['val']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if it == cfg["max_iters"]:
            break
        x, y = get_batch(train_data, bs, T, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    torch.save({"model": model.state_dict(), "config": gcfg.__dict__ if gcfg else None,
                "chars": tok.chars, "preset": a.preset}, a.out)
    model.eval()
    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)   # token 0 = '\n'
    print("\n--- sample ---")
    print(tok.decode(model.generate(ctx, a.sample_tokens)[0].tolist()))


if __name__ == "__main__":
    main()
