"""
FastAPI inference server.

Endpoints
---------
POST /generate
    Body: GenerateRequest
    Response: GenerateResponse

GET /model/info
    Response: ModelInfo
"""

from __future__ import annotations

import os
import time
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..model.transformer import GPTModel
from ..training.tokenizer import BPETokenizer
from ..utils.config import ModelConfig
from .sampler import Sampler


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Text prompt to condition generation on.")
    max_tokens: int = Field(default=200, ge=1, le=2048, description="Max new tokens to generate.")
    temperature: float = Field(default=1.0, gt=0.0, le=5.0, description="Sampling temperature.")
    top_k: Optional[int] = Field(default=50, ge=1, description="Top-k cutoff (None disables).")
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Nucleus p cutoff.")
    strategy: str = Field(
        default="top_k",
        description="Sampling strategy: 'greedy', 'temperature', 'top_k', or 'top_p'.",
    )


class GenerateResponse(BaseModel):
    generated_text: str
    tokens_generated: int
    elapsed_ms: float
    model_config_info: dict


class ModelInfo(BaseModel):
    num_params: int
    architecture: dict
    vocab_size: int


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(
    checkpoint_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    device: str = "cpu",
) -> FastAPI:
    """
    Create and configure the FastAPI application.

    Parameters
    ----------
    checkpoint_path : str | None
        Path to a `.pt` model checkpoint.  If None, falls back to
        ``checkpoints/ckpt_final.pt`` or ``checkpoints/ckpt_step_5000.pt``.
    tokenizer_path : str | None
        Path to a saved tokenizer directory.  Falls back to
        ``checkpoints/tokenizer``.
    device : str
        Torch device string.
    """
    app = FastAPI(
        title="Transformer from Scratch",
        description="GPT-style language model inference API",
        version="1.0.0",
    )

    # ------------------------------------------------------------------
    # Load model and tokenizer at startup
    # ------------------------------------------------------------------
    _state: dict = {}

    @app.on_event("startup")
    async def load_model() -> None:
        _device = torch.device(device)

        # Resolve tokenizer path
        tok_path = tokenizer_path or "checkpoints/tokenizer"
        tokenizer = BPETokenizer()
        tokenizer.load(tok_path)
        _state["tokenizer"] = tokenizer

        # Resolve checkpoint path
        ckpt_path = checkpoint_path
        if ckpt_path is None:
            candidates = [
                "checkpoints/ckpt_final.pt",
                "checkpoints/ckpt_step_5000.pt",
            ]
            for c in candidates:
                if os.path.exists(c):
                    ckpt_path = c
                    break
        if ckpt_path is None or not os.path.exists(ckpt_path):
            raise RuntimeError(
                "No checkpoint found. Train the model first with: "
                "python src/main.py train"
            )

        checkpoint = torch.load(ckpt_path, map_location=_device)
        model_cfg: ModelConfig = checkpoint["model_config"]

        model = GPTModel(model_cfg)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(_device)
        model.eval()

        _state["model"] = model
        _state["config"] = model_cfg
        _state["sampler"] = Sampler(model, device=_device)
        _state["device"] = _device
        print(f"Model loaded from {ckpt_path} ({model.num_parameters():,} params)")

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(req: GenerateRequest) -> GenerateResponse:
        if "model" not in _state:
            raise HTTPException(status_code=503, detail="Model not loaded")

        tokenizer: BPETokenizer = _state["tokenizer"]
        sampler: Sampler = _state["sampler"]
        model_cfg: ModelConfig = _state["config"]

        # Encode prompt
        prompt_ids = tokenizer.encode(req.prompt, add_special_tokens=True)
        if not prompt_ids:
            raise HTTPException(status_code=400, detail="Prompt encodes to empty sequence")

        # Determine strategy
        strategy = req.strategy
        top_k = req.top_k
        top_p = req.top_p if req.top_p is not None else 0.9

        t_start = time.perf_counter()
        generated_ids = sampler.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=req.max_tokens,
            strategy=strategy,
            temperature=req.temperature,
            top_k=top_k,
            top_p=top_p,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000

        # Decode — only the newly generated part
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        return GenerateResponse(
            generated_text=generated_text,
            tokens_generated=len(generated_ids),
            elapsed_ms=round(elapsed_ms, 2),
            model_config_info={
                "n_layers": model_cfg.n_layers,
                "n_heads": model_cfg.n_heads,
                "d_model": model_cfg.d_model,
                "max_seq_len": model_cfg.max_seq_len,
            },
        )

    @app.get("/model/info", response_model=ModelInfo)
    async def model_info() -> ModelInfo:
        if "model" not in _state:
            raise HTTPException(status_code=503, detail="Model not loaded")

        model: GPTModel = _state["model"]
        model_cfg: ModelConfig = _state["config"]

        return ModelInfo(
            num_params=model.num_parameters(),
            architecture={
                "n_layers": model_cfg.n_layers,
                "n_heads": model_cfg.n_heads,
                "d_model": model_cfg.d_model,
                "d_ff": model_cfg.d_ff,
                "max_seq_len": model_cfg.max_seq_len,
                "dropout": model_cfg.dropout,
            },
            vocab_size=model_cfg.vocab_size,
        )

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "model_loaded": "model" in _state}

    return app
