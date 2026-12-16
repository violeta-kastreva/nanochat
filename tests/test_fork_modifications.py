"""Black-box acceptance and regression tests for M1 nanochat fork modifications.

Run on Windows Python 3.12 with:
    TORCH_COMPILE_DISABLE=1 python -m pytest -v tests/test_fork_modifications.py
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

NANOCHAT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Conditional rustbpe / tiktoken stubbing (ONLY when missing on host)
# ---------------------------------------------------------------------------

def _needs_tokenizer_stub() -> bool:
    for name in ("rustbpe", "tiktoken"):
        mod = sys.modules.get(name)
        if mod is not None:
            if getattr(mod, "_is_nanochat_stub", False):
                return True
            continue
        if importlib.util.find_spec(name) is None:
            return True
    return False


class _StubEncoding:
    """Picklable byte-level tiktoken.Encoding replacement when tiktoken is missing."""

    def __init__(self, name="byte", pat_str="", mergeable_ranks=None, special_tokens=None):
        self.name = name
        self.pat_str = pat_str
        self._mergeable_ranks = dict(mergeable_ranks or {})
        self._special_tokens = dict(special_tokens or {})
        max_special = max(self._special_tokens.values(), default=255)
        self.n_vocab = max(256, max_special + 1)

    @property
    def special_tokens_set(self):
        return set(self._special_tokens.keys())

    def encode_single_token(self, text):
        return self._special_tokens[text]

    def encode_ordinary(self, text):
        return list(text.encode("utf-8"))

    def encode_ordinary_batch(self, texts, num_threads=8):
        return [list(t.encode("utf-8")) for t in texts]

    def decode(self, ids):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")

    def decode_single_token_bytes(self, token_id):
        if 0 <= token_id < 256:
            return bytes([token_id])
        return b""


class _StubRustBpeTokenizer:
    def train_from_iterator(self, text_iterator, vocab_size, pattern=""):
        for _ in text_iterator:
            pass

    def get_pattern(self):
        return ""

    def get_mergeable_ranks(self):
        return [(bytes([i]), i) for i in range(256)]


def _install_tokenizer_stubs_if_missing():
    if not _needs_tokenizer_stub():
        return
    if importlib.util.find_spec("tiktoken") is None and "tiktoken" not in sys.modules:
        tiktoken_mod = types.ModuleType("tiktoken")
        tiktoken_mod._is_nanochat_stub = True
        _StubEncoding.__module__ = "tiktoken"
        _StubEncoding.__name__ = "Encoding"
        _StubEncoding.__qualname__ = "Encoding"
        tiktoken_mod.Encoding = _StubEncoding
        tiktoken_mod.get_encoding = lambda name: _StubEncoding(name=name)
        sys.modules["tiktoken"] = tiktoken_mod
    if importlib.util.find_spec("rustbpe") is None and "rustbpe" not in sys.modules:
        rustbpe_mod = types.ModuleType("rustbpe")
        rustbpe_mod._is_nanochat_stub = True
        _StubRustBpeTokenizer.__module__ = "rustbpe"
        _StubRustBpeTokenizer.__name__ = "Tokenizer"
        _StubRustBpeTokenizer.__qualname__ = "Tokenizer"
        rustbpe_mod.Tokenizer = _StubRustBpeTokenizer
        sys.modules["rustbpe"] = rustbpe_mod


_install_tokenizer_stubs_if_missing()

from nanochat.gpt import GPT, GPTConfig  # noqa: E402
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer  # noqa: E402
import nanochat.checkpoint_manager as checkpoint_manager  # noqa: E402
import nanochat.dataset as dataset_mod  # noqa: E402
import nanochat.dataloader as dataloader_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------

def _write_sitecustomize(site_dir: Path) -> Path:
    site_dir.mkdir(parents=True, exist_ok=True)
    content = '''import importlib.util
import sys
import types

if importlib.util.find_spec("tiktoken") is None and "tiktoken" not in sys.modules:
    tiktoken_mod = types.ModuleType("tiktoken")

    class Encoding:
        def __init__(self, name="byte", pat_str="", mergeable_ranks=None, special_tokens=None):
            self.name = name
            self.pat_str = pat_str
            self._mergeable_ranks = dict(mergeable_ranks or {})
            self._special_tokens = dict(special_tokens or {})
            max_special = max(self._special_tokens.values(), default=255)
            self.n_vocab = max(256, max_special + 1)

        @property
        def special_tokens_set(self):
            return set(self._special_tokens.keys())

        def encode_single_token(self, text):
            return self._special_tokens[text]

        def encode_ordinary(self, text):
            return list(text.encode("utf-8"))

        def encode_ordinary_batch(self, texts, num_threads=8):
            return [list(t.encode("utf-8")) for t in texts]

        def decode(self, ids):
            return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")

        def decode_single_token_bytes(self, token_id):
            if 0 <= token_id < 256:
                return bytes([token_id])
            return b""

    Encoding.__module__ = "tiktoken"
    tiktoken_mod.Encoding = Encoding
    tiktoken_mod.get_encoding = lambda name: Encoding(name=name)
    sys.modules["tiktoken"] = tiktoken_mod

if importlib.util.find_spec("rustbpe") is None and "rustbpe" not in sys.modules:
    rustbpe_mod = types.ModuleType("rustbpe")

    class Tokenizer:
        def train_from_iterator(self, text_iterator, vocab_size, pattern=""):
            for _ in text_iterator:
                pass

        def get_pattern(self):
            return ""

        def get_mergeable_ranks(self):
            return [(bytes([i]), i) for i in range(256)]

    Tokenizer.__module__ = "rustbpe"
    rustbpe_mod.Tokenizer = Tokenizer
    sys.modules["rustbpe"] = rustbpe_mod
'''
    (site_dir / "sitecustomize.py").write_text(content, encoding="utf-8")
    return site_dir


def _create_tokenizer(base_dir: Path) -> RustBPETokenizer:
    tok_dir = base_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    if _needs_tokenizer_stub():
        special_tokens = {name: 256 + i for i, name in enumerate(SPECIAL_TOKENS)}
        enc = sys.modules["tiktoken"].Encoding(
            name="byte_stub",
            special_tokens=special_tokens,
        )
        tok = RustBPETokenizer(enc, "<|bos|>")
    else:
        corpus = [
            "alpha beta gamma delta epsilon zeta eta theta iota kappa",
            "the quick brown fox jumps over the lazy dog 12345",
            "nanochat training checkpoint reproducibility verification",
        ] * 16
        tok = RustBPETokenizer.train_from_iterator(
            iter(corpus), vocab_size=256 + len(SPECIAL_TOKENS) + 32
        )
    tok.save(str(tok_dir))

    vocab_size = tok.get_vocab_size()
    special_ids = {tok.encode_special(s) for s in SPECIAL_TOKENS}
    token_bytes = torch.ones(vocab_size, dtype=torch.int64)
    for sid in special_ids:
        token_bytes[sid] = 0
    torch.save(token_bytes, tok_dir / "token_bytes.pt")
    return tok


def _write_parquet_shard(path: Path, row_groups: list[list[str]]) -> None:
    schema = pa.schema([("text", pa.string())])
    with pq.ParquetWriter(str(path), schema) as writer:
        for texts in row_groups:
            writer.write_table(pa.table({"text": texts}, schema=schema))


def _prepare_synthetic_env(
    root: Path,
    num_train_shards: int = 5,
    num_rgs: int = 4,
    docs_per_rg: int = 10,
) -> tuple[Path, Path, RustBPETokenizer]:
    base_dir = root / "base"
    data_dir = base_dir / "base_data_climbmix"
    data_dir.mkdir(parents=True, exist_ok=True)

    tok = _create_tokenizer(base_dir)

    for shard_idx in range(num_train_shards):
        rgs = []
        for rg_idx in range(num_rgs):
            docs = [
                f"s{shard_idx}r{rg_idx}d{doc_idx} "
                + f"payload_{(shard_idx * 100 + rg_idx * 10 + doc_idx)} " * 8
                for doc_idx in range(docs_per_rg)
            ]
            rgs.append(docs)
        _write_parquet_shard(data_dir / f"shard_{shard_idx:05d}.parquet", rgs)

    val_rgs = [
        [
            f"val rg={rg_idx} doc={doc_idx} fixed validation text " * 8
            for doc_idx in range(docs_per_rg)
        ]
        for rg_idx in range(num_rgs)
    ]
    _write_parquet_shard(data_dir / "shard_06542.parquet", val_rgs)

    site_dir = _write_sitecustomize(root / "site_stub")
    return base_dir, site_dir, tok


def _tiny_gpt_config(*, vocab_size=320, use_value_embeds=False, n_layer=2) -> GPTConfig:
    return GPTConfig(
        sequence_len=32,
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=2,
        n_kv_head=2,
        n_embd=64,
        window_pattern="L",
        use_value_embeds=use_value_embeds,
    )


def _run_base_train(
    base_dir: Path,
    site_dir: Path,
    extra_args: list[str],
    expect_ok: bool = True,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["TORCH_COMPILE_DISABLE"] = "1"
    env["NANOCHAT_BASE_DIR"] = str(base_dir)
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(site_dir), str(NANOCHAT_ROOT)]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    cmd = [
        sys.executable,
        "-m",
        "scripts.base_train",
        "--device-type=cpu",
        "--depth=2",
        "--aspect-ratio=32",
        "--head-dim=32",
        "--max-seq-len=32",
        "--device-batch-size=2",
        "--total-batch-size=64",
        "--eval-tokens=64",
        "--eval-every=-1",
        "--core-metric-every=-1",
        "--sample-every=-1",
        "--use-value-embeds=false",
        "--window-pattern=L",
        "--run=dummy",
        *extra_args,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(NANOCHAT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"base_train failed (rc={proc.returncode})\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


# ---------------------------------------------------------------------------
# 1. GPTConfig(use_value_embeds), optimizer/forward, legacy patch & bf16 build
# ---------------------------------------------------------------------------

def test_use_value_embeds_false_vs_true():
    default_cfg = GPTConfig()
    assert default_cfg.use_value_embeds is True

    cfg_false = _tiny_gpt_config(use_value_embeds=False)
    cfg_true = _tiny_gpt_config(use_value_embeds=True)

    model_false = GPT(cfg_false)
    model_false.init_weights(model_seed=0)
    model_true = GPT(cfg_true)
    model_true.init_weights(model_seed=0)

    # ve_gate and value_embeds omitted cleanly when False
    assert len(model_false.value_embeds) == 0
    assert all(block.attn.ve_gate is None for block in model_false.transformer.h)
    sd_keys_false = list(model_false.state_dict().keys())
    assert not any("value_embeds" in k or "ve_gate" in k for k in sd_keys_false)

    # Present when True
    assert len(model_true.value_embeds) > 0
    assert any(block.attn.ve_gate is not None for block in model_true.transformer.h)

    # num_scaling_params & matmul params consistency
    counts_false = model_false.num_scaling_params()
    counts_true = model_true.num_scaling_params()
    assert counts_false["value_embeds"] == 0
    assert counts_false["total"] == sum(p.numel() for p in model_false.parameters())
    assert counts_false["total"] < counts_true["total"]
    assert model_false.num_matmul_params() < model_true.num_matmul_params()

    # setup_optimizer has no empty param groups and covers every parameter
    opt = model_false.setup_optimizer()
    assert all(len(g["params"]) > 0 for g in opt.param_groups)
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert opt_param_ids == {id(p) for p in model_false.parameters()}

    # forward + backward + optimizer step work cleanly
    idx = torch.randint(0, cfg_false.vocab_size, (2, 16))
    targets = torch.randint(0, cfg_false.vocab_size, (2, 16))
    logits = model_false(idx)
    assert logits.shape == (2, 16, cfg_false.vocab_size)
    loss = model_false(idx, targets)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()


def test_patch_missing_config_keys_and_legacy_checkpoint(tmp_path, monkeypatch):
    legacy_cfg = {"sequence_len": 32, "vocab_size": 265, "n_layer": 2, "n_head": 2, "n_kv_head": 2, "n_embd": 64}
    checkpoint_manager._patch_missing_config_keys(legacy_cfg)
    assert legacy_cfg["window_pattern"] == "L"
    assert legacy_cfg["use_value_embeds"] is True

    explicit_false = {"window_pattern": "L", "use_value_embeds": False}
    checkpoint_manager._patch_missing_config_keys(explicit_false)
    assert explicit_false["use_value_embeds"] is False

    base_dir, _, tok = _prepare_synthetic_env(tmp_path, num_train_shards=2, num_rgs=2, docs_per_rg=4)
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base_dir))

    # Save a legacy-style checkpoint (trained with value_embeds=True, missing keys in meta)
    cfg = _tiny_gpt_config(vocab_size=tok.get_vocab_size(), use_value_embeds=True)
    model = GPT(cfg)
    model.init_weights(model_seed=3)
    ckpt_dir = tmp_path / "legacy_ckpt"
    meta = {
        "step": 0,
        "val_bpb": 1.23,
        "model_config": {
            "sequence_len": cfg.sequence_len,
            "vocab_size": cfg.vocab_size,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "n_kv_head": cfg.n_kv_head,
            "n_embd": cfg.n_embd,
        },
    }
    checkpoint_manager.save_checkpoint(str(ckpt_dir), 0, model.state_dict(), None, meta, rank=0)

    loaded_model, _, loaded_meta = checkpoint_manager.build_model(
        str(ckpt_dir), 0, torch.device("cpu"), phase="eval"
    )
    assert loaded_model.config.use_value_embeds is True
    assert loaded_model.config.window_pattern == "L"
    assert loaded_meta["step"] == 0


def test_build_model_train_preserves_fp32_master_weights_from_bf16(tmp_path, monkeypatch):
    base_dir, _, tok = _prepare_synthetic_env(tmp_path, num_train_shards=2, num_rgs=2, docs_per_rg=4)
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base_dir))

    cfg = _tiny_gpt_config(vocab_size=tok.get_vocab_size(), use_value_embeds=False)
    model = GPT(cfg)
    model.init_weights(model_seed=5)
    expected_dtypes = {k: v.dtype for k, v in model.state_dict().items()}

    bf16_state = {
        k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
        for k, v in model.state_dict().items()
    }
    ckpt_dir = tmp_path / "bf16_ckpt"
    meta = {
        "step": 0,
        "val_bpb": 2.0,
        "model_config": {
            "sequence_len": cfg.sequence_len,
            "vocab_size": cfg.vocab_size,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "n_kv_head": cfg.n_kv_head,
            "n_embd": cfg.n_embd,
            "window_pattern": "L",
            "use_value_embeds": False,
        },
    }
    checkpoint_manager.save_checkpoint(str(ckpt_dir), 0, bf16_state, None, meta, rank=0)

    rebuilt, _, _ = checkpoint_manager.build_model(
        str(ckpt_dir), 0, torch.device("cpu"), phase="train"
    )
    for k, tensor in rebuilt.state_dict().items():
        assert tensor.dtype == expected_dtypes[k], f"{k}: got {tensor.dtype}, expected {expected_dtypes[k]}"
    assert rebuilt.lm_head.weight.dtype == torch.float32
    assert rebuilt.transformer.h[0].attn.c_q.weight.dtype == torch.float32


# ---------------------------------------------------------------------------
# 2. model_seed determinism & distinction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_ve", [False, True])
def test_model_seed_determinism_and_independence(use_ve):
    cfg = _tiny_gpt_config(use_value_embeds=use_ve)

    torch.manual_seed(11111)
    m_a = GPT(cfg)
    m_a.init_weights(model_seed=0)

    torch.manual_seed(99999)
    _ = torch.randn(100)  # perturb global RNG
    m_b = GPT(cfg)
    m_b.init_weights(model_seed=0)

    sd_a = m_a.state_dict()
    sd_b = m_b.state_dict()
    assert sd_a.keys() == sd_b.keys()
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"Mismatch at {k} for same model_seed=0"

    m_c = GPT(cfg)
    m_c.init_weights(model_seed=1)
    sd_c = m_c.state_dict()
    differing = [
        k for k in sd_a
        if not torch.equal(sd_a[k], sd_c[k])
    ]
    for expected_key in (
        "transformer.wte.weight",
        "lm_head.weight",
        "transformer.h.0.attn.c_q.weight",
        "transformer.h.0.mlp.c_fc.weight",
        "smear_gate.weight",
    ):
        assert expected_key in differing


# ---------------------------------------------------------------------------
# 3. dataloader.py: data_seed parity, DDP striding, val invariance, resume parity
# ---------------------------------------------------------------------------

def test_dataloader_single_shard_asserts_fast(tmp_path, monkeypatch):
    base_dir, _, tok = _prepare_synthetic_env(tmp_path, num_train_shards=1, num_rgs=2, docs_per_rg=4)
    data_dir = base_dir / "base_data_climbmix"
    # Remove the 1 train shard so only shard_06542.parquet remains (single file total)
    (data_dir / "shard_00000.parquet").unlink()
    monkeypatch.setattr(dataset_mod, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(dataloader_mod, "list_parquet_files", lambda warn_on_legacy=False: dataset_mod.list_parquet_files(data_dir=str(data_dir), warn_on_legacy=warn_on_legacy))

    with pytest.raises(AssertionError):
        loader = dataloader_mod.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tok, B=2, T=16, split="train", tokenizer_threads=1, tokenizer_batch_size=4,
            device="cpu", buffer_size=8, data_seed=0,
        )
        next(loader)


def test_dataloader_seed_parity_val_invariance_and_ddp_striding(tmp_path, monkeypatch):
    base_dir, _, tok = _prepare_synthetic_env(tmp_path, num_train_shards=6, num_rgs=4, docs_per_rg=8)
    data_dir = base_dir / "base_data_climbmix"
    monkeypatch.setattr(dataset_mod, "DATA_DIR", str(data_dir))

    def collect_batches(split, data_seed, n=6, resume=None):
        loader = dataloader_mod.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tok, B=2, T=16, split=split, tokenizer_threads=1, tokenizer_batch_size=3,
            device="cpu", resume_state_dict=resume, buffer_size=8, data_seed=data_seed,
        )
        out = []
        for _ in range(n):
            x, y, st = next(loader)
            out.append((x.clone(), y.clone(), copy.deepcopy(st)))
        return out

    # Same data_seed -> bit-identical batches and state_dict
    run_a = collect_batches("train", data_seed=0)
    run_b = collect_batches("train", data_seed=0)
    for (xa, ya, sa), (xb, yb, sb) in zip(run_a, run_b):
        assert torch.equal(xa, xb)
        assert torch.equal(ya, yb)
        assert sa == sb

    # Distinct data_seed -> distinct training sequence
    run_ds1 = collect_batches("train", data_seed=1)
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(run_a, run_ds1))

    # val split ignores data_seed and stays fixed
    val_none = collect_batches("val", data_seed=None, n=4)
    val_0 = collect_batches("val", data_seed=0, n=4)
    val_1 = collect_batches("val", data_seed=1, n=4)
    for vn, v0, v1 in zip(val_none, val_0, val_1):
        assert torch.equal(vn[0], v0[0]) and torch.equal(v0[0], v1[0])
        assert torch.equal(vn[1], v0[1]) and torch.equal(v0[1], v1[1])

    # data_seed mismatch on resume raises ValueError
    with pytest.raises(ValueError):
        collect_batches("train", data_seed=1, n=1, resume=run_a[2][2])

    # Simulated DDP world_size=2 striding
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    r0_a = collect_batches("train", data_seed=0, n=4)
    r0_b = collect_batches("train", data_seed=0, n=4)

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    r1_a = collect_batches("train", data_seed=0, n=4)

    for (x0a, _, _), (x0b, _, _) in zip(r0_a, r0_b):
        assert torch.equal(x0a, x0b)
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(r0_a, r1_a))

    # DDP checkpoint dict resume (including step-0 None per rank)
    ddp_step0_resume = {"ranks": {"0": None, "1": None}}
    r1_step0_resumed = collect_batches("train", data_seed=0, n=4, resume=ddp_step0_resume)
    for (x1a, y1a, _), (x1r, y1r, _) in zip(r1_a, r1_step0_resumed):
        assert torch.equal(x1a, x1r) and torch.equal(y1a, y1r)

    ddp_mid_resume = {"ranks": {"0": r0_a[1][2], "1": r1_a[1][2]}}
    r1_mid_resumed = collect_batches("train", data_seed=0, n=2, resume=ddp_mid_resume)
    for (x1a, y1a, _), (x1r, y1r, _) in zip(r1_a[2:], r1_mid_resumed):
        assert torch.equal(x1a, x1r) and torch.equal(y1a, y1r)


def test_dataloader_uninterrupted_vs_direct_and_two_resume_parity(tmp_path, monkeypatch):
    base_dir, _, tok = _prepare_synthetic_env(tmp_path, num_train_shards=5, num_rgs=4, docs_per_rg=9)
    data_dir = base_dir / "base_data_climbmix"
    monkeypatch.setattr(dataset_mod, "DATA_DIR", str(data_dir))

    def make_loader(resume=None):
        return dataloader_mod.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tok, B=2, T=16, split="train", tokenizer_threads=1, tokenizer_batch_size=3,
            device="cpu", resume_state_dict=resume, buffer_size=8, data_seed=42,
        )

    unint_loader = make_loader()
    unint = []
    for _ in range(8):
        x, y, st = next(unint_loader)
        unint.append((x.clone(), y.clone(), copy.deepcopy(st)))

    # Resume at batch index 2 (yields batches 3..7)
    res1_loader = make_loader(resume=copy.deepcopy(unint[2][2]))
    res1 = []
    for _ in range(5):
        x, y, st = next(res1_loader)
        res1.append((x.clone(), y.clone(), copy.deepcopy(st)))

    for idx, (exp, got) in enumerate(zip(unint[3:], res1), start=3):
        assert torch.equal(exp[0], got[0]), f"x mismatch at batch {idx}"
        assert torch.equal(exp[1], got[1]), f"y mismatch at batch {idx}"
        assert exp[2] == got[2], f"state_dict mismatch at batch {idx}"

    # Two-resume parity: take state from batch 5 of first resume and resume again for 6..7
    res2_loader = make_loader(resume=copy.deepcopy(res1[2][2]))
    res2 = []
    for _ in range(2):
        x, y, st = next(res2_loader)
        res2.append((x.clone(), y.clone(), copy.deepcopy(st)))

    for idx, (exp, got) in enumerate(zip(unint[6:], res2), start=6):
        assert torch.equal(exp[0], got[0]), f"two-resume x mismatch at batch {idx}"
        assert torch.equal(exp[1], got[1]), f"two-resume y mismatch at batch {idx}"


# ---------------------------------------------------------------------------
# 4. checkpoint_manager.py atomic writes & DDP barrier
# ---------------------------------------------------------------------------

def test_checkpoint_manager_atomic_write_and_failure_cleanup(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "atomic_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pre-write a valid step-0 checkpoint, then simulate crash while overwriting step-0
    valid_model = {"w": torch.tensor([1.0, 2.0])}
    valid_optim = {"step": 0}
    valid_meta = {"step": 0, "val_bpb": 1.5}
    checkpoint_manager.save_checkpoint(str(ckpt_dir), 0, valid_model, valid_optim, valid_meta, rank=0)
    assert not any(".tmp" in p.name for p in ckpt_dir.iterdir())

    # Simulate failure mid-torch.save for step 1 -> no target file and no .tmp leftover
    real_torch_save = torch.save

    def failing_torch_save(obj, f, *args, **kwargs):
        fname = str(getattr(f, "name", f))
        if "optim_000001" in fname:
            if hasattr(f, "write"):
                f.write(b"partial-corrupt")
            else:
                with open(fname, "wb") as fp:
                    fp.write(b"partial-corrupt")
            raise RuntimeError("simulated disk full")
        return real_torch_save(obj, f, *args, **kwargs)

    monkeypatch.setattr(checkpoint_manager.torch, "save", failing_torch_save)
    with pytest.raises(RuntimeError, match="simulated disk full"):
        checkpoint_manager.save_checkpoint(str(ckpt_dir), 1, valid_model, valid_optim, valid_meta, rank=0)

    assert not (ckpt_dir / "optim_000001_rank0.pt").exists()
    assert not (ckpt_dir / "meta_000001.json").exists()  # meta is written last
    assert not any(".tmp" in p.name for p in ckpt_dir.iterdir())

    # Simulate failure overwriting step 0 model -> existing valid file remains uncorrupted
    def failing_model_save(obj, f, *args, **kwargs):
        fname = str(getattr(f, "name", f))
        if "model_000000" in fname:
            if hasattr(f, "write"):
                f.write(b"corrupt")
            else:
                with open(fname, "wb") as fp:
                    fp.write(b"corrupt")
            raise OSError("simulated I/O error")
        return real_torch_save(obj, f, *args, **kwargs)

    monkeypatch.setattr(checkpoint_manager.torch, "save", failing_model_save)
    with pytest.raises(OSError, match="simulated I/O error"):
        checkpoint_manager.save_checkpoint(str(ckpt_dir), 0, {"w": torch.tensor([9.0])}, valid_optim, valid_meta, rank=0)

    loaded_m, _, _ = checkpoint_manager.load_checkpoint(str(ckpt_dir), 0, torch.device("cpu"))
    assert torch.equal(loaded_m["w"], torch.tensor([1.0, 2.0]))
    assert not any(".tmp" in p.name for p in ckpt_dir.iterdir())


def test_save_checkpoint_ddp_barrier_guarded_on_optimizer_data(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ddp_barrier_ckpt"
    events = []

    monkeypatch.setattr(checkpoint_manager, "is_ddp_initialized", lambda: True, raising=False)
    # Also patch torch.distributed.is_initialized / barrier in case save_checkpoint uses dist directly
    if hasattr(checkpoint_manager, "dist"):
        monkeypatch.setattr(checkpoint_manager.dist, "barrier", lambda: events.append("barrier"))
    else:
        monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))

    orig_json_dump = checkpoint_manager.json.dump

    def tracking_json_dump(*args, **kwargs):
        events.append("meta")
        return orig_json_dump(*args, **kwargs)

    monkeypatch.setattr(checkpoint_manager.json, "dump", tracking_json_dump)

    checkpoint_manager.save_checkpoint(str(ckpt_dir), 0, {"w": torch.zeros(2)}, {"opt": 1}, {"step": 0}, rank=0)
    assert events == ["barrier", "meta"]

    events.clear()
    checkpoint_manager.save_checkpoint(str(ckpt_dir), 1, {"w": torch.zeros(2)}, None, {"step": 1}, rank=0)
    assert events == ["meta"]


# ---------------------------------------------------------------------------
# 5. scripts/base_train.py CLI flags, step-0, val_bpb, pruning, resume parity
# ---------------------------------------------------------------------------

def test_base_train_step0_save_dtype_and_invalid_flags(tmp_path):
    base_dir, site_dir, _ = _prepare_synthetic_env(tmp_path, num_train_shards=3, num_rgs=3, docs_per_rg=8)

    _run_base_train(
        base_dir,
        site_dir,
        [
            "--num-iterations=0",
            "--save-steps=0",
            "--model-seed=0",
            "--data-seed=0",
            "--save-dtype=bfloat16",
            "--model-tag=step0_bf16",
        ],
    )

    ckpt_dir = base_dir / "base_checkpoints" / "step0_bf16"
    assert (ckpt_dir / "model_000000.pt").exists()
    assert (ckpt_dir / "optim_000000_rank0.pt").exists()
    assert (ckpt_dir / "meta_000000.json").exists()

    meta = json.loads((ckpt_dir / "meta_000000.json").read_text(encoding="utf-8"))
    assert meta["step"] == 0
    assert meta["data_seed"] == 0
    assert meta["model_seed"] == 0
    assert meta["world_size"] == 1
    assert meta["model_config"]["use_value_embeds"] is False
    assert isinstance(meta["val_bpb"], float) and math.isfinite(meta["val_bpb"])

    model_sd = torch.load(ckpt_dir / "model_000000.pt", map_location="cpu")
    float_tensors = [v for v in model_sd.values() if v.is_floating_point()]
    assert float_tensors and all(t.dtype == torch.bfloat16 for t in float_tensors)

    # Resuming from the bf16 checkpoint completes cleanly
    bf16_resume_dir = base_dir / "base_checkpoints" / "step0_bf16_resumed"
    shutil.copytree(ckpt_dir, bf16_resume_dir)
    _run_base_train(
        base_dir,
        site_dir,
        [
            "--num-iterations=2",
            "--resume-from-step=0",
            "--save-steps=0,2",
            "--model-seed=0",
            "--data-seed=0",
            "--save-dtype=bfloat16",
            "--model-tag=step0_bf16_resumed",
        ],
    )
    meta2 = json.loads((bf16_resume_dir / "meta_000002.json").read_text(encoding="utf-8"))
    assert isinstance(meta2["val_bpb"], float) and math.isfinite(meta2["val_bpb"])

    # Invalid --save-steps fails fast
    bad_proc = _run_base_train(
        base_dir,
        site_dir,
        ["--num-iterations=0", "--save-steps=-1", "--model-tag=bad_steps"],
        expect_ok=False,
    )
    assert bad_proc.returncode != 0

    # Non-dummy --run without wandb installed raises ImportError
    if importlib.util.find_spec("wandb") is None:
        no_wandb = _run_base_train(
            base_dir,
            site_dir,
            ["--num-iterations=0", "--run=requires_wandb", "--model-tag=no_wandb"],
            expect_ok=False,
        )
        assert no_wandb.returncode != 0
        assert "ImportError" in no_wandb.stderr


def test_base_train_schedule_val_bpb_and_optimizer_pruning(tmp_path):
    base_dir, site_dir, _ = _prepare_synthetic_env(tmp_path, num_train_shards=3, num_rgs=3, docs_per_rg=8)

    # Case A: --save-optimizer-steps=0,2 --keep-latest-optimizer=true
    _run_base_train(
        base_dir,
        site_dir,
        [
            "--num-iterations=4",
            "--save-steps=0,1,2,4",
            "--save-optimizer-steps=0,2",
            "--keep-latest-optimizer=true",
            "--model-seed=1",
            "--data-seed=0",
            "--model-tag=prune_keep_latest",
        ],
    )
    ckpt_a = base_dir / "base_checkpoints" / "prune_keep_latest"
    for s in (0, 1, 2, 4):
        assert (ckpt_a / f"model_{s:06d}.pt").exists()
        meta = json.loads((ckpt_a / f"meta_{s:06d}.json").read_text(encoding="utf-8"))
        assert isinstance(meta["val_bpb"], float) and math.isfinite(meta["val_bpb"])
    assert sorted(p.name for p in ckpt_a.glob("optim_*_rank0.pt")) == [
        "optim_000000_rank0.pt",
        "optim_000002_rank0.pt",
        "optim_000004_rank0.pt",
    ]

    # Case B: empty --save-optimizer-steps="" --keep-latest-optimizer=false -> no optim files
    _run_base_train(
        base_dir,
        site_dir,
        [
            "--num-iterations=4",
            "--save-steps=0,1,2,4",
            "--save-optimizer-steps=",
            "--keep-latest-optimizer=false",
            "--model-seed=1",
            "--data-seed=0",
            "--model-tag=prune_none",
        ],
    )
    ckpt_b = base_dir / "base_checkpoints" / "prune_none"
    for s in (0, 1, 2, 4):
        assert (ckpt_b / f"model_{s:06d}.pt").exists()
        assert (ckpt_b / f"meta_{s:06d}.json").exists()
    assert list(ckpt_b.glob("optim_*.pt")) == []


def test_base_train_uninterrupted_vs_step0_midrun_and_two_resume_parity(tmp_path):
    base_dir, site_dir, _ = _prepare_synthetic_env(tmp_path, num_train_shards=5, num_rgs=4, docs_per_rg=10)
    common = [
        "--num-iterations=4",
        "--model-seed=7",
        "--data-seed=3",
        "--save-dtype=float32",
    ]

    # 1. Uninterrupted run saving at 0, 2, 4
    _run_base_train(base_dir, site_dir, [*common, "--save-steps=0,2,4", "--model-tag=unint"])
    unint_dir = base_dir / "base_checkpoints" / "unint"

    # 2. Step-0 resume
    step0_dir = base_dir / "base_checkpoints" / "resumed_step0"
    step0_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("model_000000.pt", "optim_000000_rank0.pt", "meta_000000.json"):
        shutil.copy2(unint_dir / fn, step0_dir / fn)
    _run_base_train(
        base_dir,
        site_dir,
        [*common, "--resume-from-step=0", "--save-steps=0,2,4", "--model-tag=resumed_step0"],
    )

    # 3. Mid-run resume from step 2 -> saves 3, 4
    mid_dir = base_dir / "base_checkpoints" / "resumed_mid"
    mid_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("model_000002.pt", "optim_000002_rank0.pt", "meta_000002.json"):
        shutil.copy2(unint_dir / fn, mid_dir / fn)
    _run_base_train(
        base_dir,
        site_dir,
        [*common, "--resume-from-step=2", "--save-steps=2,3,4", "--model-tag=resumed_mid"],
    )

    # 4. Two-resume parity: resume again from step 3 of resumed_mid -> saves 4
    twice_dir = base_dir / "base_checkpoints" / "resumed_twice"
    twice_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("model_000003.pt", "optim_000003_rank0.pt", "meta_000003.json"):
        shutil.copy2(mid_dir / fn, twice_dir / fn)
    _run_base_train(
        base_dir,
        site_dir,
        [*common, "--resume-from-step=3", "--save-steps=3,4", "--model-tag=resumed_twice"],
    )

    ref_sd = torch.load(unint_dir / "model_000004.pt", map_location="cpu")
    ref_meta = json.loads((unint_dir / "meta_000004.json").read_text(encoding="utf-8"))

    for tag, d in (("resumed_step0", step0_dir), ("resumed_mid", mid_dir), ("resumed_twice", twice_dir)):
        got_sd = torch.load(d / "model_000004.pt", map_location="cpu")
        got_meta = json.loads((d / "meta_000004.json").read_text(encoding="utf-8"))

        assert got_sd.keys() == ref_sd.keys()
        for k in ref_sd:
            assert torch.equal(got_sd[k], ref_sd[k]), f"{tag} weight mismatch at {k}"
        assert got_meta["dataloader_state_dict"] == ref_meta["dataloader_state_dict"], f"{tag} dl_state mismatch"
        assert got_meta["val_bpb"] == pytest.approx(ref_meta["val_bpb"], rel=0.0, abs=1e-7)
        assert got_meta["loop_state"]["smooth_train_loss"] == pytest.approx(
            ref_meta["loop_state"]["smooth_train_loss"], rel=0.0, abs=1e-7
        )


def test_determinism_profiles_none_and_det2(monkeypatch):
    from nanochat.determinism import CACHE_KEY_TAG, CUBLAS_WORKSPACE_VALUE, apply_determinism

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        info_none = apply_determinism("none")
        assert info_none["profile"] == "none"

        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
        info_det2 = apply_determinism("det2")
        assert info_det2["profile"] == "det2"
        assert info_det2["deterministic_algorithms"] is True
        assert info_det2["cublas_workspace_config"] == CUBLAS_WORKSPACE_VALUE
        assert info_det2["dynamic_scale_rblock"] is False
        assert info_det2["autotune_local_cache"] is False
        assert info_det2["autotune_remote_cache"] is False
        assert info_det2["cache_key_tag"] == CACHE_KEY_TAG
        assert info_det2["persistent_rblock_alternative"] is False

        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
            apply_determinism("det2")

        with pytest.raises(ValueError, match="Unsupported determinism profile"):
            apply_determinism("bogus")
    finally:
        torch.use_deterministic_algorithms(prev_det)
