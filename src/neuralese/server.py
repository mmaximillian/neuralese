"""Live MLX FastAPI backend powering the Glass-Box Neuralese Web Lab.

Exposes 100% real Qwen3-4B -> Phi-4-mini MLX inference endpoints:
- POST /api/transmit : Strided Rosetta encoding, INT4/8 quant, zero-shot Wiretap,
                       and live mid-flight causal concept surgery (steer).
- POST /api/blend    : Isolated Mind A + Mind B encoding -> superpose / slerp / delta
                       -> Mind C live decoding + real cosine/difference spectrum.
- GET  /api/info     : Active models, checkpoint metadata, and measured rate-distortion curve.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import mlx.core as mx
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

from .bridge import delta, rms_normalize, slerp, steer, superpose
from .data import OAKRIDGE_PASSAGE, OAKRIDGE_QUESTION, VOYAGER_PASSAGE, format_sender_input
from .models import DualModelConfig, NeuraleseSystem

ROOT_DIR = Path(__file__).resolve().parents[2]
WEB_INDEX = ROOT_DIR / "web" / "index.html"
DEFAULT_CKPT = ROOT_DIR / "checkpoints" / "phase2b_full" / "best"


class SteerOp(BaseModel):
    concept: Optional[str] = None
    pos_word: str = ""
    neg_word: str = ""
    strength: float = 0.0
    slots: Literal["all", "first_half", "second_half"] = "all"


class TransmitRequest(BaseModel):
    passage: str = Field(..., min_length=1)
    mode: Literal["qa", "recon"] = "qa"
    question: str = ""
    stride: int = Field(2, ge=1, le=16)
    quant_bits: Optional[int] = None
    max_tokens: int = Field(96, ge=8, le=256)
    compare_english: bool = False
    steer_ops: list[SteerOp] = Field(default_factory=list)


class BlendRequest(BaseModel):
    passage_a: str = Field(..., min_length=1)
    passage_b: str = Field(..., min_length=1)
    mode: Literal["superpose", "slerp", "delta"] = "superpose"
    t: float = Field(0.5, ge=0.0, le=1.0)
    k: int = Field(24, ge=4, le=64)
    question: str = ""
    task: Literal["qa", "recon"] = "qa"
    quant_bits: Optional[int] = None
    max_tokens: int = Field(96, ge=8, le=256)


class LabEngine:
    """Thread-safe MLX runtime holding loaded Qwen3-4B + Phi-4-mini + checkpoint."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.lock = threading.Lock()
        self.checkpoint_dir = checkpoint_dir

        cfg_path = checkpoint_dir / "config.json"
        if cfg_path.exists():
            raw = json.loads(cfg_path.read_text())
            cfg = DualModelConfig(**raw)
        else:
            cfg = DualModelConfig(receiver_lora_layers=32, receiver_lora_rank=16, grad_checkpoint=False)
        cfg.grad_checkpoint = False

        t0 = time.perf_counter()
        self.system = NeuraleseSystem.from_pretrained(cfg)
        if (checkpoint_dir / "adapter.safetensors").exists():
            self.system.load_trainable(checkpoint_dir)
            self.checkpoint_loaded = True
        else:
            self.checkpoint_loaded = False
        self.load_seconds = time.perf_counter() - t0

        # Precompute centered normalized Phi-4 vocabulary matrix once for ~10ms Wiretap!
        e_phi = self.system.receiver.model.embed_tokens.weight.astype(mx.float32)
        self.e_mean = mx.mean(e_phi, axis=0, keepdims=True)
        e_c = e_phi - self.e_mean
        self.e_norm = e_c / (mx.sqrt(mx.sum(e_c * e_c, axis=-1, keepdims=True)) + 1e-8)
        mx.eval(self.e_mean, self.e_norm)

        # Load measured rate-distortion table & trained steering vectors if present.
        rd_path = checkpoint_dir.parent / "rate_distortion.json"
        self.rate_distortion: list[dict[str, Any]] = (
            json.loads(rd_path.read_text()) if rd_path.exists() else []
        )
        steer_path = checkpoint_dir.parent / "steering_vectors.npz"
        self.steering_vectors: dict[str, mx.array] = {}
        if steer_path.exists():
            raw_sv = np.load(str(steer_path))
            for k_name in raw_sv.files:
                vec = mx.array(raw_sv[k_name].astype(np.float32))[None, None, :]
                self.steering_vectors[k_name] = vec * self.system.bridge.receiver_embed_rms
            if self.steering_vectors:
                mx.eval(*self.steering_vectors.values())

    def _fast_wiretap(self, wire: mx.array, top_k: int = 5) -> list[dict[str, Any]]:
        """Decode top-k superposed concepts + 12-bin activation sparkline per wire vector."""
        p = wire[0].astype(mx.float32)  # [k, d]
        p_c = p - self.e_mean
        p_norm = p_c / (mx.sqrt(mx.sum(p_c * p_c, axis=-1, keepdims=True)) + 1e-8)
        sims = np.array(mx.matmul(p_norm, self.e_norm.T))  # [k, V]
        p_np = np.array(p)  # [k, d]
        norms = np.linalg.norm(p_np, axis=-1)

        tok = self.system.receiver_tokenizer
        pulses: list[dict[str, Any]] = []
        n_bins = 12
        d = p_np.shape[1]
        bin_w = max(1, d // n_bins)

        for idx, row in enumerate(sims):
            idxs = np.argpartition(row, -top_k)[-top_k:]
            idxs = idxs[np.argsort(row[idxs])[::-1]]
            concepts = [
                {"token": tok.decode([int(i)]), "score": round(float(row[i]), 3)}
                for i in idxs
            ]
            # 12-bin RMS energy sparkline normalized to [15..100]
            bins_raw = [
                float(np.sqrt(np.mean(p_np[idx, b * bin_w : (b + 1) * bin_w] ** 2)))
                for b in range(n_bins)
            ]
            b_max = max(bins_raw) if bins_raw else 1.0
            spark = [max(14, min(100, int(round(100.0 * v / max(b_max, 1e-6))))) for v in bins_raw]
            pulses.append(
                {
                    "index": idx + 1,
                    "l2_norm": round(float(norms[idx]), 2),
                    "concepts": concepts,
                    "spark": spark,
                }
            )
        return pulses

    def _concept_direction(self, pos_word: str, neg_word: str) -> Optional[mx.array]:
        """Build a unit-RMS contrastive concept direction in Phi-4's aligned space."""
        tok = self.system.receiver_tokenizer
        emb_table = self.system.receiver.model.embed_tokens
        vecs: list[mx.array] = []
        if pos_word.strip():
            ids_p = tok.encode(" " + pos_word.strip(), add_special_tokens=False)
            if ids_p:
                v_p = mx.mean(emb_table(mx.array(ids_p, dtype=mx.int32)).astype(mx.float32), axis=0)
                vecs.append(v_p)
        if neg_word.strip():
            ids_n = tok.encode(" " + neg_word.strip(), add_special_tokens=False)
            if ids_n:
                v_n = mx.mean(emb_table(mx.array(ids_n, dtype=mx.int32)).astype(mx.float32), axis=0)
                vecs.append(-v_n)
        if not vecs:
            return None
        direction = vecs[0] if len(vecs) == 1 else (vecs[0] + vecs[1])
        return rms_normalize(direction[None, None, :]) * self.system.bridge.receiver_embed_rms

    def _apply_steering(self, wire: mx.array, ops: list[SteerOp]) -> tuple[mx.array, float]:
        out = wire
        total_mag = 0.0
        n_slots = int(wire.shape[1])
        for op in ops:
            if abs(op.strength) < 1e-4:
                continue
            if op.concept and op.concept in self.steering_vectors:
                direction = self.steering_vectors[op.concept]
            else:
                direction = self._concept_direction(op.pos_word, op.neg_word)
            if direction is None:
                continue
            total_mag += abs(op.strength)
            if op.slots == "all" or n_slots <= 1:
                out = steer(out, direction, op.strength)
            else:
                mid = max(1, n_slots // 2)
                if op.slots == "first_half":
                    left = steer(out[:, :mid, :], direction, op.strength)
                    out = mx.concatenate([left, out[:, mid:, :]], axis=1)
                else:
                    right = steer(out[:, mid:, :], direction, op.strength)
                    out = mx.concatenate([out[:, :mid, :], right], axis=1)
        if total_mag > 0:
            out = rms_normalize(out) * self.system.bridge.receiver_embed_rms
        return out, total_mag

    def transmit(self, req: TransmitRequest) -> dict[str, Any]:
        with self.lock:
            s_tok = self.system.sender_tokenizer
            s_ids_list = s_tok.encode(format_sender_input(req.passage), add_special_tokens=False)
            if not s_ids_list:
                raise HTTPException(status_code=400, detail="Empty passage after tokenization.")
            s_ids = mx.array([s_ids_list], dtype=mx.int32)

            t0 = time.perf_counter()
            wire, _ = self.system.encode_packet(s_ids, stride=req.stride, quant_bits=req.quant_bits)
            mx.eval(wire)
            encode_ms = (time.perf_counter() - t0) * 1000.0

            wire_steered, steer_mag = self._apply_steering(wire, req.steer_ops)
            mx.eval(wire_steered)

            if req.mode == "recon":
                prompt = "Reconstruct the passage stored in memory above accurately."
            else:
                q = req.question.strip() or "Summarize the key facts from the memory above."
                prompt = f"Answer concisely based on the memory above.\nQuestion: {q}"

            t1 = time.perf_counter()
            output = self.system.generate_from_soft_tokens(
                wire_steered,
                prompt_text=prompt,
                max_tokens=req.max_tokens,
                temperature=0.0,
                use_chat_template=True,
            ).strip()
            decode_ms = (time.perf_counter() - t1) * 1000.0

            english_oracle = None
            oracle_ms = None
            if req.compare_english:
                to = time.perf_counter()
                english_oracle = self.system.generate_from_soft_tokens(
                    None,
                    prompt_text=prompt,
                    max_tokens=req.max_tokens,
                    temperature=0.0,
                    use_chat_template=True,
                    english_passage=req.passage,
                ).strip()
                oracle_ms = round((time.perf_counter() - to) * 1000.0, 1)

            pulses = self._fast_wiretap(wire_steered, top_k=5)
            n_in = len(s_ids_list)
            n_vec = int(wire_steered.shape[1])

            return {
                "output": output,
                "english_oracle": english_oracle,
                "oracle_ms": oracle_ms,
                "n_input_tokens": n_in,
                "n_wire_vectors": n_vec,
                "compression_ratio": round(n_in / max(1, n_vec), 2),
                "payload_bytes": self.system.bridge.payload_bytes(n_vec, req.quant_bits),
                "quant_bits": req.quant_bits or 16,
                "encode_ms": round(encode_ms, 1),
                "decode_ms": round(decode_ms, 1),
                "steer_magnitude": round(steer_mag, 2),
                "pulses": pulses,
            }

    def blend(self, req: BlendRequest) -> dict[str, Any]:
        with self.lock:
            s_tok = self.system.sender_tokenizer
            ids_a = mx.array([s_tok.encode(format_sender_input(req.passage_a), add_special_tokens=False)], dtype=mx.int32)
            ids_b = mx.array([s_tok.encode(format_sender_input(req.passage_b), add_special_tokens=False)], dtype=mx.int32)

            t0 = time.perf_counter()
            wire_a, _ = self.system.encode_packet(ids_a, k=req.k, quant_bits=req.quant_bits)
            wire_b, _ = self.system.encode_packet(ids_b, k=req.k, quant_bits=req.quant_bits)

            if req.mode == "superpose":
                fused = superpose(wire_a, wire_b)
                equation = f"z = normalize(α + β)  [{req.k} vecs]"
            elif req.mode == "slerp":
                fused = slerp(wire_a, wire_b, req.t)
                equation = f"z = SLERP(α, β, t={req.t:.2f})  [{req.k} vecs]"
            else:
                fused = rms_normalize(delta(wire_a, wire_b)) * self.system.bridge.receiver_embed_rms
                equation = f"z = normalize(β − proj_α(β))  [{req.k} vecs]"

            mx.eval(wire_a, wire_b, fused)
            encode_ms = (time.perf_counter() - t0) * 1000.0

            # Real cosine similarity & 32-bin subspace clash spectrum between Mind A and Mind B
            a_np = np.array(wire_a[0].astype(mx.float32))
            b_np = np.array(wire_b[0].astype(mx.float32))
            a_flat, b_flat = a_np.reshape(-1), b_np.reshape(-1)
            cos_ab = float(np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-8))

            diff_vec = np.mean(np.abs(a_np - b_np), axis=0)  # [d]
            n_bins = 32
            bw = max(1, len(diff_vec) // n_bins)
            raw_spec = [float(np.mean(diff_vec[i * bw : (i + 1) * bw])) for i in range(n_bins)]
            s_max = max(raw_spec) if raw_spec else 1.0
            clash_spectrum = [max(10, min(100, int(round(100.0 * v / max(s_max, 1e-6))))) for v in raw_spec]

            if req.task == "recon":
                prompt = "Reconstruct the passage stored in memory above accurately."
            else:
                q = req.question.strip() or "Synthesize the key facts and point out any contradictions or differences."
                prompt = f"Answer concisely based on the memory above.\nQuestion: {q}"

            t1 = time.perf_counter()
            output = self.system.generate_from_soft_tokens(
                fused,
                prompt_text=prompt,
                max_tokens=req.max_tokens,
                temperature=0.0,
                use_chat_template=True,
            ).strip()
            decode_ms = (time.perf_counter() - t1) * 1000.0

            return {
                "output": output,
                "equation": equation,
                "cos_ab": round(cos_ab, 3),
                "clash_spectrum": clash_spectrum,
                "n_wire_vectors": int(fused.shape[1]),
                "payload_bytes": self.system.bridge.payload_bytes(int(fused.shape[1]), req.quant_bits),
                "encode_ms": round(encode_ms, 1),
                "decode_ms": round(decode_ms, 1),
                "pulses": self._fast_wiretap(fused, top_k=4)[:8],
            }


def create_app(checkpoint_dir: Path = DEFAULT_CKPT) -> FastAPI:
    app = FastAPI(title="Glass-Box Neuralese Live Lab")
    engine = LabEngine(checkpoint_dir)

    @app.get("/")
    async def index() -> FileResponse:
        if not WEB_INDEX.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found.")
        return FileResponse(WEB_INDEX)

    @app.get("/reel.html")
    async def reel() -> FileResponse:
        reel_path = ROOT_DIR / "web" / "reel.html"
        if not reel_path.exists():
            raise HTTPException(status_code=404, detail="web/reel.html not found.")
        return FileResponse(reel_path)

    @app.get("/reel-20s.html")
    async def reel_20s() -> FileResponse:
        p = ROOT_DIR / "web" / "reel-20s.html"
        if not p.exists():
            raise HTTPException(status_code=404, detail="web/reel-20s.html not found.")
        return FileResponse(p)

    @app.get("/paper.html")
    async def paper() -> FileResponse:
        p = ROOT_DIR / "web" / "paper.html"
        if not p.exists():
            raise HTTPException(status_code=404, detail="web/paper.html not found.")
        return FileResponse(p)

    @app.get("/api/phase3")
    async def phase3() -> dict[str, Any]:
        w_path = ROOT_DIR / "results" / "phase3_wiretap_surgery.json"
        t_path = ROOT_DIR / "results" / "phase3_telephone.json"
        tc_path = ROOT_DIR / "results" / "phase3_telephone_cycle.json"
        return {
            "steering_concepts": sorted(engine.steering_vectors.keys()),
            "wiretap_surgery": json.loads(w_path.read_text()) if w_path.exists() else None,
            "telephone": json.loads(t_path.read_text()) if t_path.exists() else None,
            "telephone_cycle": json.loads(tc_path.read_text()) if tc_path.exists() else None,
        }

    @app.get("/api/info")
    async def info() -> dict[str, Any]:
        return {
            "sender_id": engine.system.config.sender_id,
            "receiver_id": engine.system.config.receiver_id,
            "checkpoint": str(engine.checkpoint_dir),
            "checkpoint_loaded": engine.checkpoint_loaded,
            "bridge_params": engine.system.bridge.param_count(),
            "receiver_lora_layers": engine.system.config.receiver_lora_layers,
            "load_seconds": round(engine.load_seconds, 2),
            "rate_distortion": engine.rate_distortion,
            "steering_concepts": sorted(engine.steering_vectors.keys()),
            "presets": {
                "oakridge": {"passage": OAKRIDGE_PASSAGE, "question": OAKRIDGE_QUESTION},
                "voyager": {
                    "passage": VOYAGER_PASSAGE,
                    "question": "How many languages and analog images are on Voyager 1's record?",
                },
            },
        }

    @app.post("/api/transmit")
    async def transmit(req: TransmitRequest) -> dict[str, Any]:
        return engine.transmit(req)

    @app.post("/api/blend")
    async def blend(req: BlendRequest) -> dict[str, Any]:
        return engine.blend(req)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Glass-Box Neuralese Live Lab")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    print("=" * 72)
    print(f"GLASS-BOX NEURALESE LIVE LAB -> http://{args.host}:{args.port}")
    print(f"Loading Qwen3-4B -> Phi-4-mini + checkpoint: {args.checkpoint}")
    print("=" * 72)
    app = create_app(Path(args.checkpoint))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
