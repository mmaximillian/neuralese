"""Dual-model MLX wrapper for Rosetta-Anchored Cross-Model Neuralese.

Bridges `Qwen/Qwen3-4B-Instruct-2507` (100% frozen) -> `microsoft/Phi-4-mini-instruct`
via a closed-form Rosetta Stone anchor matrix (cached in `checkpoints/rosetta_qwen3_phi4.npz`)
plus a compact RosettaMatryoshkaBridge and optional lightweight Receiver Reading LoRA.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.tuner.utils import linear_to_lora_layers
import numpy as np

from .bridge import StridedRosettaBridge

DEFAULT_SENDER_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_RECEIVER_ID = "microsoft/Phi-4-mini-instruct"
DEFAULT_ROSETTA_CACHE = Path("checkpoints/rosetta_qwen3_phi4.npz")


def _rosetta_cache_path(sender_id: str, receiver_id: str) -> Path:
    if sender_id == DEFAULT_SENDER_ID and receiver_id == DEFAULT_RECEIVER_ID:
        return DEFAULT_ROSETTA_CACHE
    s_slug = sender_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    r_slug = receiver_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return Path(f"checkpoints/rosetta_{s_slug}__to__{r_slug}.npz")


def load_or_compute_rosetta(
    sender: nn.Module,
    sender_tok: Any,
    receiver: nn.Module,
    receiver_tok: Any,
    cache_path: Optional[Path] = None,
    sender_id: str = DEFAULT_SENDER_ID,
    receiver_id: str = DEFAULT_RECEIVER_ID,
) -> tuple[mx.array, float]:
    """Load cached closed-form W_rosetta or compute it in ~3s from shared vocab anchors."""
    path = cache_path or _rosetta_cache_path(sender_id, receiver_id)
    if path.exists():
        data = np.load(str(path))
        return mx.array(data["W"].astype(np.float32)), float(data["receiver_rms"])

    from .rosetta import compute_rosetta_matrix

    W_np, r_rms, _ = compute_rosetta_matrix(sender, sender_tok, receiver, receiver_tok, ridge_lambda=0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), W=W_np.astype(np.float32), receiver_rms=np.array(r_rms, dtype=np.float32))
    return mx.array(W_np.astype(np.float32)), float(r_rms)


def forward_from_embeddings(
    model: nn.Module,
    embeddings: mx.array,
    cache: Optional[list[Any]] = None,
    grad_checkpoint: bool = False,
    tap_layers: Optional[tuple[int, ...]] = None,
) -> mx.array | tuple[mx.array, list[mx.array]]:
    """Run a decoder-only mlx_lm backbone starting from continuous embeddings.

    When `tap_layers` is provided (e.g. `(7, 15, 23, 31)` for Path A+ multi-layer
    distillation), returns `(final_normed_hidden, [h_tap_0, ...])`.
    """
    inner = model.model
    if cache is None:
        cache = [None] * len(inner.layers)
    mask = create_attention_mask(embeddings, cache[0])
    h = embeddings
    tap_set = set(tap_layers) if tap_layers is not None else set()
    tapped: list[mx.array] = []
    for idx, (layer, c) in enumerate(zip(inner.layers, cache)):
        if grad_checkpoint and c is None:
            def _ckpt_layer(params, x, ly=layer, m=mask):
                if params:
                    ly.update(params)
                return ly(x, m, None)

            h = mx.checkpoint(_ckpt_layer)(layer.trainable_parameters(), h)
        else:
            h = layer(h, mask, c)
        if idx in tap_set:
            tapped.append(h)
    out = inner.norm(h)
    if tap_layers is not None:
        return out, tapped
    return out


def hidden_to_logits(model: nn.Module, hidden: mx.array) -> mx.array:
    """Project final normalized hidden states to vocabulary logits."""
    if getattr(model.args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(hidden)
    return model.lm_head(hidden)


@dataclass
class DualModelConfig:
    sender_id: str = DEFAULT_SENDER_ID
    receiver_id: str = DEFAULT_RECEIVER_ID
    d_pack: int = 768
    bridge_heads: int = 8
    sender_lora_layers: int = 0
    sender_lora_rank: int = 16
    sender_lora_scale: float = 2.0
    receiver_lora_layers: int = 32
    receiver_lora_rank: int = 16
    receiver_lora_scale: float = 1.0
    grad_checkpoint: bool = True


class NeuraleseSystem(nn.Module):
    """End-to-end Rosetta-Anchored Cross-Model Neuralese system."""

    def __init__(
        self,
        sender: nn.Module,
        sender_tokenizer: Any,
        receiver: nn.Module,
        receiver_tokenizer: Any,
        config: DualModelConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.sender = sender
        self.receiver = receiver
        self._tokenizers = {
            "sender": sender_tokenizer,
            "receiver": receiver_tokenizer,
        }

        self.d_sender = int(sender.args.hidden_size)
        self.d_receiver = int(receiver.args.hidden_size)

        rosetta_w, receiver_rms = load_or_compute_rosetta(
            sender,
            sender_tokenizer,
            receiver,
            receiver_tokenizer,
            sender_id=config.sender_id,
            receiver_id=config.receiver_id,
        )

        self.sender.freeze()
        self.receiver.freeze()

        if config.sender_lora_layers > 0 and config.sender_lora_rank > 0:
            n_sender = min(int(config.sender_lora_layers), len(self.sender.layers))
            linear_to_lora_layers(
                self.sender,
                num_layers=n_sender,
                config={
                    "rank": config.sender_lora_rank,
                    "scale": config.sender_lora_scale,
                    "dropout": 0.0,
                    "keys": [
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.o_proj",
                    ],
                },
            )

        if config.receiver_lora_layers > 0 and config.receiver_lora_rank > 0:
            n_recv = min(int(config.receiver_lora_layers), len(self.receiver.layers))
            linear_to_lora_layers(
                self.receiver,
                num_layers=n_recv,
                config={
                    "rank": config.receiver_lora_rank,
                    "scale": config.receiver_lora_scale,
                    "dropout": 0.0,
                    "keys": [
                        "self_attn.qkv_proj",
                        "self_attn.o_proj",
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                    ],
                },
            )

        self.bridge = StridedRosettaBridge(
            d_sender=self.d_sender,
            d_receiver=self.d_receiver,
            rosetta_matrix=rosetta_w,
            receiver_embed_rms=receiver_rms,
            d_pack=config.d_pack,
            n_heads=config.bridge_heads,
        )

    @property
    def sender_tokenizer(self) -> Any:
        return self._tokenizers["sender"]

    @property
    def receiver_tokenizer(self) -> Any:
        return self._tokenizers["receiver"]

    @classmethod
    def from_pretrained(cls, config: Optional[DualModelConfig] = None) -> "NeuraleseSystem":
        cfg = config or DualModelConfig()
        sender, sender_tok = mlx_load(cfg.sender_id)
        receiver, receiver_tok = mlx_load(cfg.receiver_id)
        return cls(sender, sender_tok, receiver, receiver_tok, cfg)

    def encode_sender_from_embeddings(self, tok_embeds: mx.array) -> tuple[mx.array, mx.array]:
        """Run frozen sender directly on continuous Layer-0 embeddings (e.g., multi-hop relay)."""
        inner = self.sender.model
        h = tok_embeds.astype(inner.embed_tokens.weight.dtype)
        mask = create_attention_mask(h, None)
        n_layers = len(inner.layers)
        mid_idx = (2 * n_layers) // 3
        h_mid = None
        use_ckpt = self.config.grad_checkpoint and self.config.sender_lora_layers > 0
        for idx, layer in enumerate(inner.layers):
            if use_ckpt:
                def _ckpt_layer(params, x, ly=layer, m=mask):
                    if params:
                        ly.update(params)
                    return ly(x, m, None)

                h = mx.checkpoint(_ckpt_layer)(layer.trainable_parameters(), h)
            else:
                h = layer(h, mask, None)
            if idx == mid_idx:
                h_mid = h
        h_final = inner.norm(h)
        if h_mid is not None:
            h_mid_norm = h_mid * mx.rsqrt(mx.mean(h_mid * h_mid, axis=-1, keepdims=True) + 1e-6)
            h_fin_rms = mx.sqrt(mx.mean(h_final * h_final, axis=-1, keepdims=True) + 1e-6)
            hidden = 0.5 * (h_final + h_mid_norm * h_fin_rms)
        else:
            hidden = h_final
        if self.config.sender_lora_layers == 0:
            tok_embeds = mx.stop_gradient(tok_embeds)
            hidden = mx.stop_gradient(hidden)
        return tok_embeds, hidden

    def encode_sender_states(self, sender_input_ids: mx.array) -> tuple[mx.array, mx.array]:
        """Return `(token_embeds, mid_plus_final_hidden)` from frozen sender."""
        tok_embeds = self.sender.model.embed_tokens(sender_input_ids)
        return self.encode_sender_from_embeddings(tok_embeds)

    def encode_packet(
        self,
        sender_input_ids: mx.array,
        stride: int = 2,
        k: Optional[int] = None,
        quant_bits: Optional[int] = None,
    ) -> tuple[mx.array, mx.array]:
        """Encode passage token IDs -> `(wire_packet, receiver_soft_tokens)`."""
        tok_embeds, hidden = self.encode_sender_states(sender_input_ids)
        return self.bridge(tok_embeds, hidden, stride=stride, k=k, quant_bits=quant_bits)

    def encode_packet_from_embeddings(
        self,
        sender_embeds: mx.array,
        stride: int = 1,
        k: Optional[int] = None,
        quant_bits: Optional[int] = None,
    ) -> tuple[mx.array, mx.array]:
        """Encode continuous sender-space embeddings -> `(wire_packet, receiver_soft_tokens)`."""
        tok_embeds, hidden = self.encode_sender_from_embeddings(sender_embeds)
        return self.bridge(tok_embeds, hidden, stride=stride, k=k, quant_bits=quant_bits)

    def wiretap_topk(self, wire_packet: mx.array, top_k: int = 5) -> list[list[tuple[str, float]]]:
        """Zero-shot Glass-Box Wiretap: decode superposed concepts inside each vector!

        Subtracts the global vocabulary mean embedding before cosine similarity so
        content concepts surface cleanly above high-frequency stopwords.
        """
        e_phi = self.receiver.model.embed_tokens.weight.astype(mx.float32)  # [V, d]
        e_mean = mx.mean(e_phi, axis=0, keepdims=True)
        e_c = e_phi - e_mean
        e_norm = e_c / (mx.sqrt(mx.sum(e_c * e_c, axis=-1, keepdims=True)) + 1e-8)
        p_c = wire_packet[0].astype(mx.float32) - e_mean  # [k, d]
        p_norm = p_c / (mx.sqrt(mx.sum(p_c * p_c, axis=-1, keepdims=True)) + 1e-8)
        sims = np.array(mx.matmul(p_norm, e_norm.T))  # [k, V]
        out: list[list[tuple[str, float]]] = []
        for row in sims:
            idxs = np.argpartition(row, -top_k)[-top_k:]
            idxs = idxs[np.argsort(row[idxs])[::-1]]
            out.append([(self.receiver_tokenizer.decode([int(i)]), float(row[i])) for i in idxs])
        return out

    def receiver_loss(
        self,
        soft_tokens: mx.array,
        prompt_ids: mx.array,
        target_ids: mx.array,
        prefix_ids: Optional[mx.array] = None,
    ) -> mx.array:
        """Cross-entropy loss on `target_ids` conditioned on `[prefix?, soft_tokens, prompt_ids]`."""
        prompt_embeds = self.receiver.model.embed_tokens(prompt_ids)
        target_embeds = self.receiver.model.embed_tokens(target_ids)
        soft_cast = soft_tokens.astype(prompt_embeds.dtype)

        parts: list[mx.array] = []
        p0 = 0
        if prefix_ids is not None and int(prefix_ids.shape[1]) > 0:
            parts.append(self.receiver.model.embed_tokens(prefix_ids))
            p0 = int(prefix_ids.shape[1])
        parts.append(soft_cast)
        parts.append(prompt_embeds)
        if int(target_ids.shape[1]) > 1:
            parts.append(target_embeds[:, :-1, :])

        seq_embeds = mx.concatenate(parts, axis=1)
        hidden = forward_from_embeddings(
            self.receiver, seq_embeds, cache=None, grad_checkpoint=self.config.grad_checkpoint
        )
        k = int(soft_tokens.shape[1])
        p = int(prompt_ids.shape[1])
        pred_hidden = hidden[:, (p0 + k + p - 1) :, :]
        logits = hidden_to_logits(self.receiver, pred_hidden)
        return nn.losses.cross_entropy(logits.astype(mx.float32), target_ids, reduction="mean")

    def receiver_distill_loss(
        self,
        soft_tokens: mx.array,
        english_passage_ids: mx.array,
        prompt_ids: mx.array,
        target_ids: mx.array,
        prefix_ids: Optional[mx.array] = None,
        kl_weight: float = 0.5,
        hidden_weight: float = 2.0,
        temperature: float = 1.5,
    ) -> mx.array:
        """Path A+ Multi-Layer Internal Feature Distillation (Layers 8, 16, 24, 32).

        Aligns Phi-4's internal brain states at 4 depths (`L/4, L/2, 3L/4, L`) plus
        output logits between `Phi-4(real English)` and `Phi-4(Neuralese_s)`.
        """
        prompt_embeds = self.receiver.model.embed_tokens(prompt_ids)
        target_embeds = self.receiver.model.embed_tokens(target_ids)
        soft_cast = soft_tokens.astype(prompt_embeds.dtype)
        eng_embeds = self.receiver.model.embed_tokens(english_passage_ids)

        p0 = 0
        prefix_embeds = None
        if prefix_ids is not None and int(prefix_ids.shape[1]) > 0:
            prefix_embeds = self.receiver.model.embed_tokens(prefix_ids)
            p0 = int(prefix_ids.shape[1])

        def _assemble(mem_embeds: mx.array) -> mx.array:
            parts: list[mx.array] = []
            if prefix_embeds is not None:
                parts.append(prefix_embeds)
            parts.append(mem_embeds)
            parts.append(prompt_embeds)
            if int(target_ids.shape[1]) > 1:
                parts.append(target_embeds[:, :-1, :])
            return mx.concatenate(parts, axis=1)

        n_layers = len(self.receiver.layers)
        tap_layers = (n_layers // 4 - 1, n_layers // 2 - 1, (3 * n_layers) // 4 - 1, n_layers - 1)

        # Teacher forward (real English, no grad) tapping layers 8, 16, 24, 32
        t_seq = _assemble(eng_embeds)
        t_hidden_full, t_taps = forward_from_embeddings(
            self.receiver, t_seq, cache=None, grad_checkpoint=False, tap_layers=tap_layers
        )
        t_hidden_full = mx.stop_gradient(t_hidden_full)
        t_taps = [mx.stop_gradient(x) for x in t_taps]

        l_eng = int(english_passage_ids.shape[1])
        p = int(prompt_ids.shape[1])
        t_pred_hidden = t_hidden_full[:, (p0 + l_eng + p - 1) :, :]
        t_logits = mx.stop_gradient(hidden_to_logits(self.receiver, t_pred_hidden).astype(mx.float32))

        # Student forward (compressed Neuralese) tapping the same 4 depths
        s_seq = _assemble(soft_cast)
        s_hidden_full, s_taps = forward_from_embeddings(
            self.receiver,
            s_seq,
            cache=None,
            grad_checkpoint=self.config.grad_checkpoint,
            tap_layers=tap_layers,
        )
        k = int(soft_tokens.shape[1])
        s_pred_hidden = s_hidden_full[:, (p0 + k + p - 1) :, :]
        s_logits = hidden_to_logits(self.receiver, s_pred_hidden).astype(mx.float32)

        # 1) Gold CE
        ce_loss = nn.losses.cross_entropy(s_logits, target_ids, reduction="mean")

        # 2) Dense Logit KL
        t_probs = mx.softmax(t_logits / temperature, axis=-1)
        t_log_probs = nn.log_softmax(t_logits / temperature, axis=-1)
        s_log_probs = nn.log_softmax(s_logits / temperature, axis=-1)
        kl_loss = mx.mean(mx.sum(t_probs * (t_log_probs - s_log_probs), axis=-1)) * (temperature * temperature)

        # 3) Multi-Layer Internal Hidden Cosine Alignment (layers 8, 16, 24, 32)
        layer_cos_losses: list[mx.array] = []
        for s_h, t_h in zip(s_taps, t_taps):
            s_sl = s_h[:, (p0 + k) :, :].astype(mx.float32)
            t_sl = t_h[:, (p0 + l_eng) :, :].astype(mx.float32)
            s_n = s_sl / (mx.sqrt(mx.sum(s_sl * s_sl, axis=-1, keepdims=True)) + 1e-6)
            t_n = t_sl / (mx.sqrt(mx.sum(t_sl * t_sl, axis=-1, keepdims=True)) + 1e-6)
            layer_cos_losses.append(mx.mean(1.0 - mx.sum(s_n * t_n, axis=-1)))
        multi_layer_cos = sum(layer_cos_losses) / float(len(layer_cos_losses))

        return ce_loss + kl_weight * kl_loss + hidden_weight * multi_layer_cos

    def generate_from_soft_tokens(
        self,
        soft_tokens: Optional[mx.array],
        prompt_text: str,
        max_tokens: int = 96,
        temperature: float = 0.0,
        use_chat_template: bool = False,
        english_passage: Optional[str] = None,
    ) -> str:
        """Fast KV-cached decoding from receiver given Rosetta-Neuralese soft tokens (or English oracle)."""
        tok = self.receiver_tokenizer
        eos_ids: set[int] = set()
        if getattr(tok, "eos_token_id", None) is not None:
            eos = tok.eos_token_id
            if isinstance(eos, (list, tuple, set)):
                eos_ids.update(int(x) for x in eos)
            else:
                eos_ids.add(int(eos))

        if use_chat_template:
            from .data import build_chat_parts

            prefix_list, suffix_list, stop_id = build_chat_parts(tok, prompt_text)
            eos_ids.add(int(stop_id))
            suffix_embeds = self.receiver.model.embed_tokens(mx.array([suffix_list], dtype=mx.int32))
            dtype = suffix_embeds.dtype
            parts: list[mx.array] = []
            if prefix_list:
                parts.append(self.receiver.model.embed_tokens(mx.array([prefix_list], dtype=mx.int32)))
            if english_passage is not None:
                eng_ids = mx.array([tok.encode(english_passage, add_special_tokens=False)], dtype=mx.int32)
                parts.append(self.receiver.model.embed_tokens(eng_ids))
            elif soft_tokens is not None:
                parts.append(soft_tokens.astype(dtype))
            parts.append(suffix_embeds)
            prefill_embeds = mx.concatenate(parts, axis=1)
        else:
            prompt_ids = mx.array([tok.encode(prompt_text)], dtype=mx.int32)
            prompt_embeds = self.receiver.model.embed_tokens(prompt_ids)
            prefill_embeds = (
                mx.concatenate([soft_tokens.astype(prompt_embeds.dtype), prompt_embeds], axis=1)
                if soft_tokens is not None
                else prompt_embeds
            )

        cache = make_prompt_cache(self.receiver)
        hidden = forward_from_embeddings(self.receiver, prefill_embeds, cache=cache, grad_checkpoint=False)
        logits = hidden_to_logits(self.receiver, hidden[:, -1:, :])[:, 0, :]

        generated: list[int] = []
        for _ in range(max_tokens):
            if temperature <= 0.0:
                next_tok = mx.argmax(logits, axis=-1)
            else:
                next_tok = mx.random.categorical(logits / float(temperature))
            mx.eval(next_tok)
            tok_id = int(next_tok.item())
            if tok_id in eos_ids:
                break
            generated.append(tok_id)
            next_in = mx.array([[tok_id]], dtype=mx.int32)
            logits = self.receiver(next_in, cache=cache)[:, -1, :]

        return tok.decode(generated)

    def save_trainable(self, out_dir: str | Path) -> None:
        """Save only bridge + optional LoRA weights and config JSON."""
        path = Path(out_dir)
        path.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(self.trainable_parameters()))
        mx.save_safetensors(str(path / "adapter.safetensors"), weights)
        (path / "config.json").write_text(json.dumps(asdict(self.config), indent=2))

    def load_trainable(self, in_dir: str | Path) -> None:
        """Load bridge + optional LoRA weights from a checkpoint directory."""
        path = Path(in_dir)
        weights = mx.load(str(path / "adapter.safetensors"))
        self.update(tree_unflatten(list(weights.items())))
        mx.eval(self.parameters())
