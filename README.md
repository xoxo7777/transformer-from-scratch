# Transformer from Scratch

A GPT-style causal language model built entirely from scratch using PyTorch — no HuggingFace `transformers` library. The goal is a transparent, well-documented implementation that demonstrates how attention, transformers, and language-model training actually work.

---

## Architecture decisions

### Model: GPT-style decoder-only transformer

The model follows the GPT-2 architecture:

| Component | Choice | Rationale |
|---|---|---|
| Attention | Multi-head self-attention with causal mask | Autoregressive LM requires no future tokens to be visible |
| Norm placement | Pre-LN (norm before sub-layer) | More stable gradients than Post-LN; no need for careful LR warmup tricks |
| Positional encoding | Learned embeddings (GPT-style) | Simpler than sinusoidal; performs comparably on short contexts |
| Activation | GELU | Standard for GPT models; smoother than ReLU |
| Weight tying | LM head shares weights with token embedding | Reduces parameter count; improves perplexity |
| LayerNorm | Implemented from scratch (no `nn.LayerNorm`) | Demonstrates the math; population std for numerical stability |

### Default configuration (trainable on CPU in ~30 min)

```
n_layers    = 6
n_heads     = 6
d_model     = 384
d_ff        = 1536   (4 × d_model)
max_seq_len = 256
dropout     = 0.1
vocab_size  = 8000   (BPE)
```

Approximate parameter count: ~10 M

### Training

- **Optimiser**: AdamW with weight decay 0.1 on weight matrices, 0.0 on biases / LayerNorm params
- **LR schedule**: cosine decay with linear warmup (100 steps warmup, 5 000 total steps)
- **Gradient clipping**: max norm 1.0
- **Mixed precision**: `torch.cuda.amp` (disabled automatically on CPU)

---

## Project structure

```
transformer-from-scratch/
  src/
    model/
      layer_norm.py           LayerNorm from scratch
      attention.py            MultiHeadAttention + causal_mask
      feed_forward.py         PositionwiseFeedForward (GELU)
      positional_encoding.py  Sinusoidal + Learned PE
      transformer_block.py    Pre-LN TransformerBlock
      transformer.py          GPTModel (forward + generate)
    training/
      tokenizer.py            BPETokenizer (wraps tokenizers lib)
      dataset.py              TextDataset (sliding-window)
      trainer.py              Trainer (AdamW + cosine LR + AMP + checkpoints)
    data/
      shakespeare.py          Download tiny Shakespeare
      prepare.py              Tokenise + train/val split + DataLoaders
    inference/
      sampler.py              greedy / temperature / top-k / top-p
      api.py                  FastAPI: POST /generate, GET /model/info
    utils/
      config.py               ModelConfig + TrainConfig dataclasses
      visualization.py        Loss curve + attention heatmap plots
    main.py                   CLI entry point
  tests/
    test_attention.py         6 tests
    test_transformer.py       5 tests
    test_tokenizer.py         4 tests
    test_sampler.py           5 tests
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train

```bash
# Download data, train tokenizer, train model (default config)
python src/main.py train

# Larger model on GPU
python src/main.py train --device cuda --n-layers 12 --n-heads 12 --d-model 768 --max-steps 20000

# Resume from a checkpoint
python src/main.py train --resume checkpoints/ckpt_step_2000.pt
```

Training produces:
- `checkpoints/tokenizer/tokenizer.json` — BPE vocabulary
- `checkpoints/ckpt_step_<N>.pt` — periodic checkpoints
- `checkpoints/ckpt_final.pt` — final model
- `plots/loss_curve.png` — training + validation loss curve

### 3. Generate text

```bash
python src/main.py generate "To be, or not to be"

# More options
python src/main.py generate "KING LEAR:" \
  --max-tokens 300 \
  --temperature 0.8 \
  --top-k 50 \
  --strategy top_k
```

### 4. Serve the inference API

```bash
python src/main.py serve --host 0.0.0.0 --port 8000
```

Then:

```bash
# Generate
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "HAMLET:", "max_tokens": 100, "temperature": 0.8, "top_k": 50}'

# Model info
curl http://localhost:8000/model/info

# Health check
curl http://localhost:8000/health
```

### 5. Run tests

```bash
pytest tests/ -v
```

---

## Docker

### Build and train

```bash
docker-compose run train
```

### Serve

```bash
docker-compose up serve
```

### Run tests

```bash
docker-compose run test
```

---

## Implementation details

### Scaled dot-product attention

```
scores  = Q @ K^T / sqrt(d_k)           # (B, H, T, T)
scores  = masked_fill(mask==0, -1e9)     # causal mask
weights = softmax(scores, dim=-1)        # (B, H, T, T)
output  = weights @ V                    # (B, H, T, d_k)
```

The causal mask is a lower-triangular boolean matrix; future positions receive a score of -1e9 before softmax, producing effectively zero attention weight.

### Pre-norm residual

```
x = x + dropout(attention(layernorm(x)))
x = x + dropout(ffn(layernorm(x)))
```

This ordering (pre-LN) keeps the residual stream intact and leads to more stable gradients compared to the original post-LN formulation.

### Cosine LR schedule with warmup

```
if step < warmup_steps:
    lr = max_lr * step / warmup_steps
else:
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))
```

### Weight tying

The LM head matrix and the token embedding matrix share weights:

```python
self.lm_head.weight = self.token_embedding.weight
```

This reduces the parameter count by `vocab_size × d_model` (≈ 3 M for the default config) and has been shown empirically to improve perplexity.

---

## API reference

### `POST /generate`

| Field | Type | Default | Description |
|---|---|---|---|
| `prompt` | string | required | Text to condition on |
| `max_tokens` | int | 200 | Tokens to generate |
| `temperature` | float | 1.0 | Sampling temperature |
| `top_k` | int | 50 | Top-k cutoff |
| `top_p` | float | null | Nucleus p threshold |
| `strategy` | string | `"top_k"` | `greedy` / `temperature` / `top_k` / `top_p` |

Response:

```json
{
  "generated_text": "...",
  "tokens_generated": 42,
  "elapsed_ms": 312.5,
  "model_config_info": {"n_layers": 6, "n_heads": 6, "d_model": 384, "max_seq_len": 256}
}
```

### `GET /model/info`

```json
{
  "num_params": 10234880,
  "architecture": {"n_layers": 6, "n_heads": 6, "d_model": 384, "d_ff": 1536, "max_seq_len": 256, "dropout": 0.1},
  "vocab_size": 8000
}
```

---

## References

- Vaswani et al., "Attention Is All You Need" (2017)
- Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, 2019)
- Karpathy, "nanoGPT" — [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)
- Karpathy, "char-rnn" tiny Shakespeare dataset
