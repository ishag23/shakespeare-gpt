"""Tests for mcp_server.py: service logic, the MCP protocol surface, and a real stdio subprocess.

All tests use a tiny synthetic checkpoint written to tmp_path, so they are fast and do not depend
on the 9 MB trained model.
"""
import math
import pickle
import sys
import threading
from pathlib import Path

import pytest
import torch
from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mcp_server as ms  # noqa: E402
from data import CharTokenizer  # noqa: E402
from model import GPT, BigramLanguageModel, GPTConfig  # noqa: E402

CORPUS = "First Citizen:\nBefore we proceed any further, hear me speak.\n\n" * 30
CHARS = sorted(set(CORPUS))


def save_ckpt(path, bigram=False):
    torch.manual_seed(0)
    if bigram:
        model, cfg = BigramLanguageModel(len(CHARS)), None
    else:
        gcfg = GPTConfig(vocab_size=len(CHARS), block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
        model, cfg = GPT(gcfg), gcfg.__dict__
    torch.save({"model": model.state_dict(), "config": cfg, "chars": CHARS, "preset": "test"}, path)


@pytest.fixture
def root(tmp_path):
    save_ckpt(tmp_path / "checkpoint.pt")
    save_ckpt(tmp_path / "bigram.pt", bigram=True)
    (tmp_path / "input.txt").write_text(CORPUS, encoding="utf-8")
    (tmp_path / "train_small.log").write_text("step 0: train 4.2\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def svc(root):
    return ms.GPTService(root=root, device="cpu")


# ------------------------------------------------------------------ service
def test_generate_is_reproducible_and_seed_sensitive(svc):
    a = svc.generate("First", 40, 1.0, seed=7)
    b = svc.generate("First", 40, 1.0, seed=7)
    c = svc.generate("First", 40, 1.0, seed=8)
    assert a.completion == b.completion and a.tokens_generated == 40
    assert a.completion != c.completion


def test_generate_does_not_touch_global_rng(svc):
    svc.info()   # warm up: building the module (random init) before load_state_dict consumes global RNG
    torch.manual_seed(123)
    before = torch.rand(1).item()
    torch.manual_seed(123)
    svc.generate("First", 10, 1.0, seed=1)
    assert torch.rand(1).item() == before


def test_generate_threadsafe_same_seed(svc):
    results = []
    ts = [threading.Thread(target=lambda: results.append(svc.generate("First", 30, 1.0, 5).completion))
          for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(results)) == 1 and len(results) == 6


def test_generate_empty_prompt_defaults_to_newline(svc):
    assert svc.generate("", 5, 1.0, 0).prompt == "\n"


def test_prompt_longer_than_block_size_is_cropped_not_crashed(svc):
    assert svc.generate("First Citizen:\n" * 5, 5, 1.0, 0).tokens_generated == 5   # 75 chars > block 16


@pytest.mark.parametrize("kw", [dict(max_new_tokens=0), dict(max_new_tokens=ms.MAX_NEW_TOKENS + 1),
                                dict(temperature=0), dict(temperature=-1), dict(temperature=float("nan")),
                                dict(temperature=99)])
def test_generate_validates_numeric_bounds(svc, kw):
    args = dict(prompt="a", max_new_tokens=5, temperature=1.0, seed=0) | kw
    with pytest.raises(ms.UserError):
        svc.generate(**args)


def test_unknown_character_is_a_user_error_with_hint(svc):
    with pytest.raises(ms.UserError, match="vocabulary"):
        svc.generate("é", 5, 1.0, 0)


def test_text_length_limit(svc):
    with pytest.raises(ms.UserError, match="limit"):
        svc.generate("a" * (ms.MAX_TEXT_CHARS + 1), 5, 1.0, 0)


def test_next_chars_is_sorted_and_normalised(svc):
    d = svc.next_chars("First", top_k=5)
    ps = [c.probability for c in d.top]
    assert ps == sorted(ps, reverse=True) and len(ps) == 5 and sum(ps) <= 1 + 1e-6
    assert 0 <= d.entropy_nats <= math.log(len(CHARS)) + 1e-4
    assert svc.next_chars("First", top_k=50).top
    with pytest.raises(ms.UserError):
        svc.next_chars("", 3)
    with pytest.raises(ms.UserError):
        svc.next_chars("a", 0)


def test_untrained_model_scores_near_uniform(svc):
    s = svc.score("First Citizen:\nBefore we")
    # random init => loss ~ ln(V) => perplexity ~ V
    assert s.perplexity == pytest.approx(s.uniform_baseline_perplexity, rel=0.25)
    with pytest.raises(ms.UserError):
        svc.score("a")


def test_score_handles_text_spanning_many_windows(svc):
    s = svc.score(CORPUS[:200])             # block_size 16 -> 13 windows
    assert s.chars_scored == 199


def test_score_matches_manual_nll_for_one_window(svc):
    text = "First Citizen:"
    ids = CharTokenizer(CORPUS).encode(text)
    model, _ = svc._ready()
    x, y = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
    _, loss = model(x, y)
    assert svc.score(text).mean_nll_nats == pytest.approx(loss.item(), rel=1e-5)


def test_encode_decode_roundtrip_and_bad_ids(svc):
    e = svc.encode("hear me")
    assert svc.decode(e.ids) == "hear me"
    with pytest.raises(ms.UserError):
        svc.decode([0, 9999])
    with pytest.raises(ms.UserError):
        svc.decode([-1])


def test_list_and_load_checkpoints(svc):
    svc.load("bigram.pt")
    names = {c.name: c.active for c in svc.list_checkpoints()}
    assert names == {"bigram.pt": True, "checkpoint.pt": False}
    info = svc.info()
    assert info.kind == "bigram" and info.block_size is None
    assert svc.generate("a", 5, 1.0, 0).tokens_generated == 5     # bigram path works too


@pytest.mark.parametrize("name", ["../checkpoint.pt", "/etc/passwd", "nope.pt", "checkpoint.pt/../bigram.pt", ""])
def test_load_rejects_anything_not_in_the_listing(svc, name):
    with pytest.raises(ms.UserError, match="unknown checkpoint"):
        svc.load(name)


def test_malicious_pickle_checkpoint_is_not_executed(root, svc, tmp_path):
    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (marker.write_text, ("x",))

    with open(root / "evil.pt", "wb") as f:
        pickle.dump(Evil(), f)
    with pytest.raises(Exception):
        svc.load("evil.pt")
    assert not marker.exists()          # weights_only=True refused to run it


def test_corpus_slice_bounds(svc):
    assert svc.corpus_slice(0, 5) == "First"
    for start, length in [(-1, 5), (0, 0), (0, ms.MAX_CORPUS_SLICE + 1), (10**9, 5)]:
        with pytest.raises(ms.UserError):
            svc.corpus_slice(start, length)


def test_training_log_truncates_big_files(svc, root):
    (root / "train_small.log").write_text("x" * (ms.MAX_LOG_CHARS + 500))
    out = svc.training_log()
    assert out.startswith("...(truncated)") and len(out) < ms.MAX_LOG_CHARS + 50


# ------------------------------------------------------------------ MCP protocol (in-memory)
@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(svc):
    async with Client(ms.build_server(svc), raise_exceptions=True) as c:
        yield c


@pytest.mark.anyio
async def test_lists_expected_tools(client):
    names = {t.name for t in (await client.list_tools()).tools}
    assert names == {"model_info", "list_checkpoints", "load_checkpoint", "generate_text",
                     "next_char_probabilities", "score_text", "encode_text", "decode_ids"}


@pytest.mark.anyio
async def test_tool_schemas_describe_inputs_and_outputs(client):
    tool = next(t for t in (await client.list_tools()).tools if t.name == "generate_text")
    assert set(tool.input_schema["properties"]) == {"prompt", "max_new_tokens", "temperature", "seed"}
    assert "completion" in tool.output_schema["properties"]
    assert tool.description and "seed" in tool.description


@pytest.mark.anyio
async def test_generate_returns_structured_content(client):
    r = await client.call_tool("generate_text", {"prompt": "First", "max_new_tokens": 12, "seed": 3})
    assert not r.is_error
    assert r.structured_content["tokens_generated"] == 12
    assert len(r.structured_content["completion"]) == 12


@pytest.mark.anyio
async def test_user_errors_are_visible_to_the_model(client):
    r = await client.call_tool("generate_text", {"prompt": "é"})
    assert r.is_error and "vocabulary" in r.content[0].text


@pytest.mark.anyio
async def test_schema_violations_are_errors_not_crashes(client):
    r = await client.call_tool("generate_text", {"max_new_tokens": "lots"})
    assert r.is_error


@pytest.mark.anyio
async def test_unexpected_exceptions_do_not_leak_internals(svc):
    def boom(*a, **k):
        raise RuntimeError("secret /Users/someone/path")
    svc.generate = boom
    async with Client(ms.build_server(svc)) as c:
        r = await c.call_tool("generate_text", {})
    assert r.is_error and "secret" not in r.content[0].text


@pytest.mark.anyio
async def test_load_checkpoint_tool_switches_model(client):
    r = await client.call_tool("load_checkpoint", {"name": "bigram.pt"})
    assert r.structured_content["kind"] == "bigram"
    r = await client.call_tool("load_checkpoint", {"name": "../x.pt"})
    assert r.is_error


@pytest.mark.anyio
async def test_resources_and_templates(client):
    uris = {str(r.uri) for r in (await client.list_resources()).resources}
    assert {"gpt://model/info", "gpt://training/log"} <= uris
    tpl = (await client.list_resource_templates()).resource_templates
    assert [t.uri_template for t in tpl] == ["gpt://corpus/{start}/{length}"]
    assert (await client.read_resource("gpt://corpus/0/5")).contents[0].text == "First"
    assert "step 0" in (await client.read_resource("gpt://training/log")).contents[0].text
    assert '"vocab_size"' in (await client.read_resource("gpt://model/info")).contents[0].text


@pytest.mark.anyio
async def test_bad_resource_read_is_a_protocol_error(client):
    with pytest.raises(Exception):
        await client.read_resource("gpt://corpus/0/999999")


@pytest.mark.anyio
async def test_prompt_renders(client):
    p = await client.get_prompt("write_scene", {"speaker": "Hamlet"})
    assert "HAMLET" in p.messages[0].content.text and "generate_text" in p.messages[0].content.text


# ------------------------------------------------------------------ real stdio subprocess
@pytest.mark.anyio
async def test_stdio_subprocess_end_to_end(root):
    params = StdioServerParameters(
        command=sys.executable, args=["mcp_server.py"], cwd=str(ROOT),
        env={"GPT_MCP_DIR": str(root), "GPT_MCP_LOG": "WARNING"},
    )
    async with Client(params) as c:
        assert c.server_info.name == "build-gpt"
        a = await c.call_tool("generate_text", {"prompt": "First", "max_new_tokens": 20, "seed": 9})
        b = await c.call_tool("generate_text", {"prompt": "First", "max_new_tokens": 20, "seed": 9})
        assert not a.is_error and a.structured_content == b.structured_content
