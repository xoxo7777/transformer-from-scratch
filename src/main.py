#!/usr/bin/env python3
"""
Command-line interface for the Transformer-from-Scratch project.

Usage
-----
  python src/main.py train
      Download Shakespeare, train tokenizer, train GPT model,
      save checkpoints and loss plot.

  python src/main.py generate "To be or not to be"
      Load the latest checkpoint and generate text from a prompt.

  python src/main.py serve [--host HOST] [--port PORT]
      Launch the FastAPI inference server.

  python src/main.py download-data
      Download the tiny Shakespeare dataset only.
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow running as: python src/main.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch


# ---------------------------------------------------------------------------
# Sub-command: train
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    from src.utils.config import ModelConfig, TrainConfig
    from src.model.transformer import GPTModel
    from src.training.trainer import Trainer
    from src.data.prepare import prepare_data

    model_cfg = ModelConfig(
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
        d_ff=args.d_model * 4,
        max_seq_len=args.seq_len,
        dropout=args.dropout,
        vocab_size=args.vocab_size,   # will be overwritten by tokenizer
    )

    train_cfg = TrainConfig(
        data_path=args.data_path,
        tokenizer_path=args.tokenizer_path,
        checkpoint_dir=args.checkpoint_dir,
        plot_dir=args.plot_dir,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        grad_clip=args.grad_clip,
        vocab_size=args.vocab_size,
        use_amp=not args.no_amp,
    )

    # Device
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Prepare data
    train_loader, val_loader, tokenizer = prepare_data(train_cfg, model_cfg)

    # Build model
    model = GPTModel(model_cfg)
    print(f"Model: {model.num_parameters():,} trainable parameters")
    print(f"Architecture: {model_cfg}")

    # Resume from checkpoint if requested
    trainer = Trainer(
        model=model,
        model_config=model_cfg,
        train_config=train_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()


# ---------------------------------------------------------------------------
# Sub-command: generate
# ---------------------------------------------------------------------------

def cmd_generate(args: argparse.Namespace) -> None:
    from src.utils.config import ModelConfig
    from src.model.transformer import GPTModel
    from src.training.tokenizer import BPETokenizer
    from src.inference.sampler import Sampler

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        candidates = [
            os.path.join(args.checkpoint_dir, "ckpt_final.pt"),
            os.path.join(args.checkpoint_dir, "ckpt_step_5000.pt"),
        ]
        for c in candidates:
            if os.path.exists(c):
                ckpt_path = c
                break
    if ckpt_path is None or not os.path.exists(ckpt_path):
        print("No checkpoint found. Train the model first: python src/main.py train")
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model_cfg: ModelConfig = checkpoint["model_config"]

    model = GPTModel(model_cfg)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load tokenizer
    tok_path = args.tokenizer_path
    tokenizer = BPETokenizer()
    tokenizer.load(tok_path)

    sampler = Sampler(model, device=device)

    prompt = args.prompt
    print(f"\nPrompt: {prompt!r}")
    print("-" * 60)

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    generated_ids = sampler.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_tokens,
        strategy=args.strategy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    full_ids = prompt_ids + generated_ids
    generated_text = tokenizer.decode(full_ids, skip_special_tokens=True)
    print(generated_text)
    print("-" * 60)
    print(f"Generated {len(generated_ids)} tokens.")


# ---------------------------------------------------------------------------
# Sub-command: serve
# ---------------------------------------------------------------------------

def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    from src.inference.api import create_app

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    app = create_app(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer_path,
        device=device,
    )
    uvicorn.run(app, host=args.host, port=args.port)


# ---------------------------------------------------------------------------
# Sub-command: download-data
# ---------------------------------------------------------------------------

def cmd_download_data(args: argparse.Namespace) -> None:
    from src.data.shakespeare import download_shakespeare
    download_shakespeare(save_path=args.data_path, force=args.force)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Transformer from Scratch — GPT-style language model",
    )

    # Shared options
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--device", default="auto", help="Torch device (auto/cpu/cuda)")
    shared.add_argument(
        "--tokenizer-path",
        default="checkpoints/tokenizer",
        dest="tokenizer_path",
    )
    shared.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
        dest="checkpoint_dir",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------
    # train
    # ------------------------------------------------------------------
    p_train = sub.add_parser("train", parents=[shared], help="Train the GPT model")
    p_train.add_argument("--data-path", default="data/shakespeare.txt", dest="data_path")
    p_train.add_argument("--plot-dir", default="plots", dest="plot_dir")
    p_train.add_argument("--n-layers", type=int, default=6, dest="n_layers")
    p_train.add_argument("--n-heads", type=int, default=6, dest="n_heads")
    p_train.add_argument("--d-model", type=int, default=384, dest="d_model")
    p_train.add_argument("--seq-len", type=int, default=256, dest="seq_len")
    p_train.add_argument("--dropout", type=float, default=0.1)
    p_train.add_argument("--vocab-size", type=int, default=8000, dest="vocab_size")
    p_train.add_argument("--batch-size", type=int, default=32, dest="batch_size")
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--warmup-steps", type=int, default=100, dest="warmup_steps")
    p_train.add_argument("--max-steps", type=int, default=5000, dest="max_steps")
    p_train.add_argument("--grad-clip", type=float, default=1.0, dest="grad_clip")
    p_train.add_argument(
        "--no-amp", action="store_true", dest="no_amp",
        help="Disable mixed-precision training",
    )
    p_train.add_argument("--resume", default=None, help="Path to checkpoint to resume from")

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------
    p_gen = sub.add_parser("generate", parents=[shared], help="Generate text from a prompt")
    p_gen.add_argument("prompt", help="Text prompt")
    p_gen.add_argument("--max-tokens", type=int, default=200, dest="max_tokens")
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=50, dest="top_k")
    p_gen.add_argument("--top-p", type=float, default=0.9, dest="top_p")
    p_gen.add_argument(
        "--strategy",
        default="top_k",
        choices=["greedy", "temperature", "top_k", "top_p"],
    )
    p_gen.add_argument("--checkpoint", default=None, help="Path to checkpoint file")

    # ------------------------------------------------------------------
    # serve
    # ------------------------------------------------------------------
    p_serve = sub.add_parser("serve", parents=[shared], help="Launch the FastAPI server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--checkpoint", default=None)

    # ------------------------------------------------------------------
    # download-data
    # ------------------------------------------------------------------
    p_dl = sub.add_parser("download-data", help="Download the Shakespeare dataset")
    p_dl.add_argument("--data-path", default="data/shakespeare.txt", dest="data_path")
    p_dl.add_argument("--force", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "train": cmd_train,
        "generate": cmd_generate,
        "serve": cmd_serve,
        "download-data": cmd_download_data,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
