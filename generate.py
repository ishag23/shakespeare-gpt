"""Sample text from a saved checkpoint: python generate.py --ckpt checkpoint.pt --tokens 1000 --prompt 'ROMEO:'"""
import argparse

import torch

from data import CharTokenizer
from model import BigramLanguageModel, GPT, GPTConfig
from train import pick_device


def load(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device)
    tok = CharTokenizer("".join(ck["chars"]))
    model = BigramLanguageModel(tok.vocab_size) if ck["config"] is None else GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), tok


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoint.pt")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--prompt", default="\n")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    device = pick_device()
    torch.manual_seed(a.seed)
    model, tok = load(a.ckpt, device)
    idx = torch.tensor([tok.encode(a.prompt)], dtype=torch.long, device=device)
    print(tok.decode(model.generate(idx, a.tokens, a.temperature)[0].tolist()))


if __name__ == "__main__":
    main()
