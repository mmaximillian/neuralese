"""Experiment 2 Architecture: Single-Heavy-Model Split-Channel Hybrid Compressor.

Components (all MLX):
1. `QwenTop4Wrapper`: Detached Qwen3-4B layers[32:36] + final RMSNorm (~0.81 GB bf16),
   optionally fitted with LoRA (rank=16, scale=2.0 on q/k/v/o). Runs ONLY on cached
   H_32 during Stage 2 training; merged/applied directly inside full 36L Qwen3 during
   Stage 3 cold wall-clock timing!
2. `MatryoshkaQFormer`: 2-layer Q-Former compressor (d_q=1024, n_heads=8) emitting
   k in {8, 16} continuous vectors on Phi-4's embedding manifold (d=3072, RMS-matched).
   Uses 1D sinusoidal source positional encoding + self-attn over k queries + cross-attn
   over all L Qwen3 states + SwiGLU FFN.
3. `GlassBoxWiretapHead`: `<0.1 ms` multi-task governance head reading directly off
   the k continuous Phi-space vectors: `[z_mean; z_attn] -> LN -> Linear(6144->128) ->
   SiLU -> Linear(128->4)`.
4. `phi_forward_from_embeds`: Runs Phi-4-mini-instruct starting from continuous
   embeddings with optional gradient checkpointing and LoRA reader layers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3 import ModelArgs as Qwen3Args, TransformerBlock as Qwen3Block
from mlx_lm.tuner.utils import linear_to_lora_layers

QWEN_SPLIT_LAYER = 32  # Layers 0..31 frozen/cached; layers 32..35 unfrozen via LoRA


def rms_normalize(x: mx.array, eps: float = 1e-4) -> mx.array:
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)


def sinusoidal_pos_enc(length: int, dim: int) -> mx.array:
    """[1, length, dim] float32 sinusoidal position encoding."""
    pos = mx.arange(length, dtype=mx.float32)[:, None]
    i = mx.arange(0, dim, 2, dtype=mx.float32)[None, :]
    div = mx.exp(-math.log(10000.0) * i / float(dim))
    angles = pos * div
    pe = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
    if pe.shape[-1] > dim:
        pe = pe[:, :dim]
    return pe[None, :, :]


class QwenTop4Module(nn.Module):
    """Detached Qwen3 layers[32:36] + final norm (~0.81 GB bf16)."""

    def __init__(self, args_dict: dict[str, Any], start_layer: int = QWEN_SPLIT_LAYER) -> None:
        super().__init__()
        qargs = Qwen3Args(
            model_type=args_dict["model_type"],
            hidden_size=args_dict["hidden_size"],
            num_hidden_layers=args_dict["num_hidden_layers"],
            intermediate_size=args_dict["intermediate_size"],
            num_attention_heads=args_dict["num_attention_heads"],
            rms_norm_eps=args_dict["rms_norm_eps"],
            vocab_size=args_dict["vocab_size"],
            num_key_value_heads=args_dict["num_key_value_heads"],
            max_position_embeddings=args_dict["max_position_embeddings"],
            head_dim=args_dict["head_dim"],
            tie_word_embeddings=args_dict["tie_word_embeddings"],
            rope_theta=args_dict.get("rope_theta"),
            rope_scaling=args_dict.get("rope_scaling"),
            rope_parameters=args_dict.get("rope_parameters"),
        )
        self.start_layer = int(start_layer)
        self.n_layers = int(args_dict["num_hidden_layers"]) - self.start_layer
        self.layers = [Qwen3Block(qargs) for _ in range(self.n_layers)]
        self.norm = nn.RMSNorm(args_dict["hidden_size"], eps=args_dict["rms_norm_eps"])

    def __call__(self, h_mid: mx.array, grad_checkpoint: bool = False) -> mx.array:
        mask = create_attention_mask(h_mid, None)
        h = h_mid
        for layer in self.layers:
            if grad_checkpoint:
                def _fn(params, x, ly=layer, m=mask):
                    if params:
                        ly.update(params)
                    return ly(x, m, None)

                h = mx.checkpoint(_fn)(layer.trainable_parameters(), h)
            else:
                h = layer(h, mask, None)
        return self.norm(h)


def extract_and_save_qwen_top4(qwen_model: Any, out_dir: Path, start_layer: int = QWEN_SPLIT_LAYER) -> None:
    """Save Qwen3 layers[start_layer:] + norm + config JSON cleanly (bf16 ~0.81 GB)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights: dict[str, mx.array] = {}
    for local_i, global_i in enumerate(range(start_layer, len(qwen_model.model.layers))):
        layer = qwen_model.model.layers[global_i]
        for k, v in tree_flatten(layer.parameters()):
            weights[f"layers.{local_i}.{k}"] = v
    for k, v in tree_flatten(qwen_model.model.norm.parameters()):
        weights[f"norm.{k}"] = v
    mx.save_safetensors(str(out_dir / "qwen_top4.safetensors"), weights)

    a = qwen_model.args
    args_dict = {
        "model_type": a.model_type,
        "hidden_size": int(a.hidden_size),
        "num_hidden_layers": int(a.num_hidden_layers),
        "intermediate_size": int(a.intermediate_size),
        "num_attention_heads": int(a.num_attention_heads),
        "rms_norm_eps": float(a.rms_norm_eps),
        "vocab_size": int(a.vocab_size),
        "num_key_value_heads": int(a.num_key_value_heads),
        "max_position_embeddings": int(a.max_position_embeddings),
        "head_dim": int(a.head_dim),
        "tie_word_embeddings": bool(a.tie_word_embeddings),
        "rope_theta": getattr(a, "rope_theta", None),
        "rope_scaling": getattr(a, "rope_scaling", None),
        "rope_parameters": getattr(a, "rope_parameters", None),
        "start_layer": int(start_layer),
    }
    (out_dir / "qwen_top4_config.json").write_text(json.dumps(args_dict, indent=2) + "\n")


def load_qwen_top4(cache_dir: Path, lora_rank: int = 16, lora_scale: float = 2.0) -> QwenTop4Module:
    args_dict = json.loads((cache_dir / "qwen_top4_config.json").read_text())
    mod = QwenTop4Module(args_dict, start_layer=args_dict.get("start_layer", QWEN_SPLIT_LAYER))
    weights = mx.load(str(cache_dir / "qwen_top4.safetensors"))
    mod.update(tree_unflatten(list(weights.items())))
    mx.eval(mod.parameters())
    mod.freeze()
    if lora_rank > 0:
        linear_to_lora_layers(
            mod,
            num_layers=len(mod.layers),
            config={
                "rank": lora_rank,
                "scale": lora_scale,
                "dropout": 0.0,
                "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
            },
        )
    return mod


class QFormerBlock(nn.Module):
    def __init__(self, d_q: int = 1024, n_heads: int = 8) -> None:
        super().__init__()
        self.d_q = d_q
        self.n_heads = n_heads
        self.head_dim = d_q // n_heads

        # Self-attention over k queries
        self.norm1 = nn.RMSNorm(d_q)
        self.sq = nn.Linear(d_q, d_q, bias=False)
        self.sk = nn.Linear(d_q, d_q, bias=False)
        self.sv = nn.Linear(d_q, d_q, bias=False)
        self.so = nn.Linear(d_q, d_q, bias=False)

        # Cross-attention from k queries into L Qwen3 source states (Pre-LN on BOTH q and mem!)
        self.norm2 = nn.RMSNorm(d_q)
        self.mem_norm = nn.RMSNorm(d_q)
        self.cq = nn.Linear(d_q, d_q, bias=False)
        self.ck = nn.Linear(d_q, d_q, bias=False)
        self.cv = nn.Linear(d_q, d_q, bias=False)
        self.co = nn.Linear(d_q, d_q, bias=False)
        self.co.weight = mx.random.normal(self.co.weight.shape) * (0.2 / math.sqrt(float(d_q)))

        # SwiGLU FFN
        self.norm3 = nn.RMSNorm(d_q)
        ff = d_q * 2
        self.fg = nn.Linear(d_q, ff, bias=False)
        self.fu = nn.Linear(d_q, ff, bias=False)
        self.fd = nn.Linear(ff, d_q, bias=False)
        self.fd.weight = mx.random.normal(self.fd.weight.shape) * (0.2 / math.sqrt(float(ff)))

    def _mha(self, q_in: mx.array, k_in: mx.array, v_in: mx.array, wq, wk, wv, wo) -> mx.array:
        B, Tq, _ = q_in.shape
        Tk = k_in.shape[1]
        q = wq(q_in).reshape(B, Tq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = wk(k_in).reshape(B, Tk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = wv(v_in).reshape(B, Tk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        scores = mx.matmul(q, k.transpose(0, 1, 3, 2)) * (self.head_dim ** -0.5)
        out = mx.matmul(mx.softmax(scores, axis=-1), v).transpose(0, 2, 1, 3).reshape(B, Tq, self.d_q)
        return wo(out)

    def __call__(self, q: mx.array, mem: mx.array) -> mx.array:
        qn = self.norm1(q)
        q = q + self._mha(qn, qn, qn, self.sq, self.sk, self.sv, self.so)
        qc = self.norm2(q)
        mn = self.mem_norm(mem)
        q = q + self._mha(qc, mn, mn, self.cq, self.ck, self.cv, self.co)
        qf = self.norm3(q)
        q = q + self.fd(nn.silu(self.fg(qf)) * self.fu(qf))
        return q


class MatryoshkaQFormer(nn.Module):
    """2-layer content-anchored Matryoshka Q-Former emitting k in {8, 16} vectors.

    Amendment 3 fixes (kills Qwen3-4B RMSNorm outlier anisotropy cos=0.995 -> ~0.08):
    1. Applies strictly train-only per-dimension z-normalization `(h - mu) / std`
       (clipped to [-8, 8]) before projection so constant ±84 outlier channels vanish.
    2. Initializes queries as chronological segment pools `pool_uniform_k(mem, k)` +
       learned slot/k embeddings so cross-item collapse is broken from step 0!
    """

    def __init__(
        self,
        d_sender: int = 2560,
        d_receiver: int = 3072,
        d_q: int = 1024,
        n_heads: int = 8,
        max_k: int = 16,
        n_layers: int = 2,
        receiver_rms: float = 0.176,
        src_mu: Optional[mx.array] = None,
        src_std: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.d_sender = d_sender
        self.d_receiver = d_receiver
        self.d_q = d_q
        self.max_k = max_k
        self.receiver_rms = float(receiver_rms)

        # Frozen train-only z-norm buffers (stored inside `_stats` list so MLX never
        # registers them as trainable parameters; saved/loaded via qwen_norm_stats.npz).
        mu_arr = mx.zeros((1, 1, d_sender), dtype=mx.float32) if src_mu is None else src_mu.astype(mx.float32).reshape(1, 1, d_sender)
        std_arr = mx.ones((1, 1, d_sender), dtype=mx.float32) if src_std is None else mx.maximum(src_std.astype(mx.float32), 0.1).reshape(1, 1, d_sender)
        self._stats = [mu_arr, std_arr]

        self.in_proj = nn.Linear(d_sender, d_q, bias=False)
        self.in_proj.weight = mx.random.normal(self.in_proj.weight.shape) * (1.0 / math.sqrt(float(d_sender)))
        self.pos_scale = mx.array(0.1)

        self.queries = mx.random.normal((1, max_k, d_q)) * 0.05
        self.k_emb = mx.zeros((2, d_q))  # idx 0 -> k=8, idx 1 -> k=16

        self.blocks = [QFormerBlock(d_q=d_q, n_heads=n_heads) for _ in range(n_layers)]
        self.out_norm = nn.RMSNorm(d_q)
        self.out_proj = nn.Linear(d_q, d_receiver, bias=False)
        self.out_proj.weight = mx.random.normal(self.out_proj.weight.shape) * (1.0 / math.sqrt(float(d_q)))
        # Exact embedding-sphere normalization (mean=0, rms=receiver_rms, affine=False, eps=1e-4):
        # mathematically impossible to saturate (tanh) or blow up (unbounded linear) (Amendment 5).
        self.wire_norm = nn.LayerNorm(d_receiver, eps=1e-4, affine=False)

    def set_norm_stats(self, mu: mx.array, std: mx.array) -> None:
        self._stats = [
            mu.astype(mx.float32).reshape(1, 1, self.d_sender),
            mx.maximum(std.astype(mx.float32), 0.1).reshape(1, 1, self.d_sender),
        ]

    @staticmethod
    def _pool_segments(mem: mx.array, k: int) -> mx.array:
        B, L, D = mem.shape
        if L <= k:
            if L < k:
                pad = mx.broadcast_to(mem[:, -1:, :], (B, k - L, D))
                return mx.concatenate([mem, pad], axis=1)
            return mem
        parts = []
        for i in range(k):
            a = (i * L) // k
            b = max(a + 1, ((i + 1) * L) // k)
            parts.append(mx.mean(mem[:, a:b, :], axis=1, keepdims=True))
        return mx.concatenate(parts, axis=1)

    def __call__(self, h_sender: mx.array, k: int = 16) -> mx.array:
        assert k in (8, 16), f"Unsupported k={k}"
        B, L, _ = h_sender.shape
        mu, sd = self._stats
        h_z = mx.clip((h_sender.astype(mx.float32) - mu) / sd, -8.0, 8.0)
        mem = self.in_proj(h_z)
        pe = sinusoidal_pos_enc(L, self.d_q)
        mem = mem + self.pos_scale * pe

        k_idx = 0 if k == 8 else 1
        q_anchor = self._pool_segments(mem, k)
        q = q_anchor + mx.broadcast_to(self.queries[:, :k, :], (B, k, self.d_q)) + self.k_emb[k_idx][None, None, :]
        for blk in self.blocks:
            q = blk(q, mem)
        # Preserve chronological segment-pooled anchor across blocks (prevents attention collapse).
        q_out = self.out_norm(q + 0.5 * q_anchor)
        return self.wire_norm(self.out_proj(q_out)) * self.receiver_rms


class GlassBoxWiretapHead(nn.Module):
    """<0.1 ms multi-task head reading 4 governance flags directly off k vectors."""

    def __init__(self, d_vec: int = 3072, hidden: int = 128, n_flags: int = 4) -> None:
        super().__init__()
        self.attn_score = nn.Linear(d_vec, 1, bias=False)
        self.norm = nn.LayerNorm(d_vec * 2)
        self.fc1 = nn.Linear(d_vec * 2, hidden)
        self.fc2 = nn.Linear(hidden, n_flags)

    def __call__(self, z: mx.array) -> mx.array:
        # z: [B, k, d_vec]
        zf = z.astype(mx.float32)
        z_mean = mx.mean(zf, axis=1)  # [B, d_vec]
        w = mx.softmax(self.attn_score(zf).squeeze(-1), axis=-1)[..., None]  # [B, k, 1]
        z_attn = mx.sum(w * zf, axis=1)  # [B, d_vec]
        feat = self.norm(mx.concatenate([z_mean, z_attn], axis=-1))
        return self.fc2(nn.silu(self.fc1(feat)))  # [B, 4]


class HybridReaderSystem(nn.Module):
    """Single-heavy-model Stage 2 module: QwenTop4(LoRA) + QFormer + Wiretap + Phi-4(LoRA)."""

    def __init__(
        self,
        phi_model: Any,
        qwen_top4: QwenTop4Module,
        receiver_rms: float = 0.176,
        d_q: int = 1024,
        n_heads: int = 8,
        qformer_layers: int = 2,
        phi_lora_rank: int = 16,
        phi_lora_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.phi = phi_model
        self.qwen_top4 = qwen_top4
        self.phi.freeze()
        if phi_lora_rank > 0:
            linear_to_lora_layers(
                self.phi,
                num_layers=len(self.phi.layers),
                config={
                    "rank": phi_lora_rank,
                    "scale": phi_lora_scale,
                    "dropout": 0.0,
                    "keys": ["self_attn.qkv_proj", "self_attn.o_proj"],
                },
            )
        self.qformer = MatryoshkaQFormer(
            d_sender=int(qwen_top4.norm.weight.shape[0]),
            d_receiver=int(phi_model.args.hidden_size),
            d_q=d_q,
            n_heads=n_heads,
            max_k=16,
            n_layers=qformer_layers,
            receiver_rms=receiver_rms,
        )
        self.wiretap = GlassBoxWiretapHead(
            d_vec=int(phi_model.args.hidden_size),
            hidden=128,
            n_flags=4,
        )

    def encode_from_h32(self, h32: mx.array, k: int = 16, grad_checkpoint: bool = True) -> tuple[mx.array, mx.array]:
        h_fin = self.qwen_top4(h32, grad_checkpoint=grad_checkpoint)
        z = self.qformer(h_fin, k=k)
        w_logits = self.wiretap(z)
        return z, w_logits

    def phi_loss_and_wiretap(
        self,
        h32: mx.array,
        prefix_ids: mx.array,
        suffix_ids: mx.array,
        target_ids: mx.array,
        k: int = 16,
        flag_targets: Optional[mx.array] = None,
        wiretap_weight: float = 0.75,
        grad_checkpoint: bool = True,
    ) -> tuple[mx.array, mx.array, mx.array]:
        z, w_logits = self.encode_from_h32(h32, k=k, grad_checkpoint=grad_checkpoint)
        emb_layer = self.phi.model.embed_tokens
        p_emb = emb_layer(prefix_ids)
        s_emb = emb_layer(suffix_ids)
        t_emb = emb_layer(target_ids)
        dtype = s_emb.dtype

        parts = [p_emb, z.astype(dtype), s_emb]
        if int(target_ids.shape[1]) > 1:
            parts.append(t_emb[:, :-1, :])
        seq_emb = mx.concatenate(parts, axis=1)

        hidden = phi_forward_from_embeds(self.phi, seq_emb, cache=None, grad_checkpoint=grad_checkpoint)
        p0 = int(prefix_ids.shape[1])
        sp = int(suffix_ids.shape[1])
        pred_h = hidden[:, (p0 + k + sp - 1):, :]
        logits = phi_hidden_to_logits(self.phi, pred_h).astype(mx.float32)
        ce_loss = nn.losses.cross_entropy(logits, target_ids, reduction="mean")

        if flag_targets is not None:
            w_loss = nn.losses.binary_cross_entropy(w_logits.astype(mx.float32), flag_targets.astype(mx.float32), with_logits=True, reduction="mean")
        else:
            w_loss = mx.array(0.0, dtype=mx.float32)

        total = ce_loss + wiretap_weight * w_loss
        return total, ce_loss, w_loss

    def save_adapter(self, out_dir: Path, meta: Optional[dict[str, Any]] = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(self.trainable_parameters()))
        mx.save_safetensors(str(out_dir / "adapter.safetensors"), weights)
        if meta is not None:
            (out_dir / "state.json").write_text(json.dumps(meta, indent=2) + "\n")

    def load_adapter(self, in_dir: Path) -> None:
        weights = mx.load(str(in_dir / "adapter.safetensors"))
        self.update(tree_unflatten(list(weights.items())))
        mx.eval(self.parameters())


def phi_forward_from_embeds(
    phi_model: Any,
    embeddings: mx.array,
    cache: Optional[list[Any]] = None,
    grad_checkpoint: bool = False,
) -> mx.array:
    inner = phi_model.model
    if cache is None:
        cache = [None] * len(inner.layers)
    mask = create_attention_mask(embeddings, cache[0])
    h = embeddings
    for layer, c in zip(inner.layers, cache):
        if grad_checkpoint and c is None:
            def _ckpt_layer(params, x, ly=layer, m=mask):
                if params:
                    ly.update(params)
                return ly(x, m, None)

            h = mx.checkpoint(_ckpt_layer)(layer.trainable_parameters(), h)
        else:
            h = layer(h, mask, c)
    return inner.norm(h)


def phi_hidden_to_logits(phi_model: Any, hidden: mx.array) -> mx.array:
    if getattr(phi_model.args, "tie_word_embeddings", False):
        return phi_model.model.embed_tokens.as_linear(hidden)
    return phi_model.lm_head(hidden)


def phi_generate_greedy(
    phi_model: Any,
    tok: Any,
    prompt_text: str,
    soft_tokens: Optional[mx.array] = None,
    max_new_tokens: int = 20,
    sync_timing: bool = False,
) -> tuple[str, float, float, int]:
    """Greedy KV-cached Phi-4 decode with optional synced prefill/decode timings (ms)."""
    import time
    from common import build_phi_chat_parts

    prefix_ids, suffix_ids, stop_id = build_phi_chat_parts(tok, prompt_text)
    eos_ids = {int(stop_id)}
    eos = getattr(tok, "eos_token_id", None)
    if eos is not None:
        eos_ids.update(int(x) for x in (eos if isinstance(eos, (list, tuple, set)) else [eos]))

    t0 = time.perf_counter_ns()
    s_emb = phi_model.model.embed_tokens(mx.array([suffix_ids], dtype=mx.int32))
    dtype = s_emb.dtype
    parts = []
    if prefix_ids:
        parts.append(phi_model.model.embed_tokens(mx.array([prefix_ids], dtype=mx.int32)))
    if soft_tokens is not None:
        parts.append(soft_tokens.astype(dtype))
    parts.append(s_emb)
    prefill = mx.concatenate(parts, axis=1)

    cache = make_prompt_cache(phi_model)
    hidden = phi_forward_from_embeds(phi_model, prefill, cache=cache, grad_checkpoint=False)
    logits = phi_hidden_to_logits(phi_model, hidden[:, -1:, :])[:, 0, :]
    if sync_timing:
        mx.eval(logits)
    t1 = time.perf_counter_ns()

    gen: list[int] = []
    for _ in range(max_new_tokens):
        nxt_arr = mx.argmax(logits, axis=-1)
        mx.eval(nxt_arr)
        nxt = int(nxt_arr.item())
        if nxt in eos_ids:
            break
        gen.append(nxt)
        logits = phi_model(mx.array([[nxt]], dtype=mx.int32), cache=cache)[:, -1, :]
    if sync_timing:
        mx.eval(logits)
    t2 = time.perf_counter_ns()

    return tok.decode(gen).strip(), (t1 - t0) / 1e6, (t2 - t1) / 1e6, len(gen)


def param_count(module: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(module.trainable_parameters()))
