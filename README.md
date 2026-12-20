# build-gpt — "Let's build GPT: from scratch, in code, spelled out"

A character-level, decoder-only Transformer trained on Tiny Shakespeare, rebuilt from Karpathy's lecture.

| File | What it is |
|---|---|
| `data.py` | char tokenizer, 90/10 split, random-window batching (`y` = `x` shifted by one) |
| `model.py` | `BigramLanguageModel` baseline, `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `GPT`, sampling |
| `train.py` | AdamW training loop, averaged `estimate_loss`, presets (`bigram`, `small`, `video`) |
| `generate.py` | sample from a saved checkpoint |
| `tests/test_gpt.py` | 17 tests (causality, SDPA equivalence, init loss = ln V, overfit, e2e CLI) |

```bash
python3.12 -m venv .venv && .venv/bin/pip install torch pytest pytest-cov
.venv/bin/python train.py --preset small        # ~5 min on Apple silicon
.venv/bin/python generate.py --tokens 1000 --prompt "ROMEO:"
.venv/bin/python -m pytest --cov=.
```
`input.txt` = Tiny Shakespeare (karpathy/char-rnn).

## MCP server

`mcp_server.py` exposes the trained model to any MCP client (Claude Code, Claude Desktop, the MCP Inspector) over stdio, built on the official Python SDK v2 (`MCPServer`).

```bash
.venv/bin/pip install mcp                       # SDK v2 (mcp>=2)
.venv/bin/python mcp_server.py                  # speaks MCP on stdin/stdout; logs go to stderr
.venv/bin/python -m pytest tests/test_mcp_server.py
```

| Kind | Name | Purpose |
|---|---|---|
| tool | `generate_text` | sample a continuation (`prompt`, `max_new_tokens`, `temperature`, `seed`) |
| tool | `next_char_probabilities` | top-k next characters + entropy |
| tool | `score_text` | perplexity of a string vs. the uniform baseline |
| tool | `model_info`, `list_checkpoints`, `load_checkpoint` | inspect / switch `bigram.pt` ↔ `checkpoint.pt` |
| tool | `encode_text`, `decode_ids` | the character tokenizer |
| resource | `gpt://model/info`, `gpt://training/log`, `gpt://corpus/{start}/{length}` | read-only context |
| prompt | `write_scene` | scaffolds a play-formatted generation |

Claude Code picks the server up from `.mcp.json` in this folder (approve it on first use). Env knobs: `GPT_MCP_DIR`, `GPT_MCP_CKPT`, `GPT_MCP_DEVICE` (default `cpu`), `GPT_MCP_LOG`.
