# Attention Rollout Live

> Watch a language model think — token by token, layer by layer.

An interactive visualizer that animates transformer attention weights in real time as a local LLM generates text. Every new token shows exactly which prior tokens the model attended to, across all 28 layers and 12 heads. Built for Apple Silicon, no cloud API required.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Node 18+](https://img.shields.io/badge/node-18%2B-green)
![License MIT](https://img.shields.io/badge/license-MIT-yellow)
![Platform macOS Apple Silicon](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-lightgrey)

---

## What it does

Type a prompt, hit **Generate**, and watch:

- **Token stream** — generated tokens appear one at a time with attention bars below each one showing how much the current token "looked at" each prior token
- **Attention heatmap** — a 2D grid (rows = generation steps, columns = source tokens) that fills in as the model generates, colored on a warm ramp from transparent → amber → red
- **Layer scrubber** — slide through all 28 layers or hit play to animate through them; an entropy sparkline shows which layers have focused vs. diffuse attention
- **Head selector** — switch between the averaged view and any individual attention head
- **Scrubbing** — click any token or heatmap cell to freeze the view at that generation step

---

## Stack

| Layer | Tech |
|-------|------|
| Model | [Qwen2-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2-1.5B-Instruct) — 28 layers, 12 heads |
| Inference | PyTorch 2.x · MPS (Apple Silicon GPU) · `float32` |
| Backend | FastAPI · Server-Sent Events (SSE) |
| Frontend | React 18 · Vite · D3 · Tailwind CSS |

---

## Prerequisites

- macOS with Apple Silicon (M1 / M2 / M3 / M4)
- Python ≥ 3.11 — install via [Homebrew](https://brew.sh): `brew install python@3.11`
- Node.js ≥ 18 — install via [nvm](https://github.com/nvm-sh/nvm) or [Homebrew](https://brew.sh): `brew install node`

No Hugging Face token needed — both models are public.

---

## Quick start

```bash
git clone https://github.com/your-username/attention-rollout.git
cd attention-rollout
make setup
```

Then open two terminals:

```bash
# Terminal 1
make run-backend
```

```bash
# Terminal 2
make run-frontend
```

Open **http://localhost:5173**.

The model (~3 GB) downloads on first run and is cached by Hugging Face Hub. Watch for:

```
INFO model — Ready — layers=28  heads=12  vocab=151936
```

---

## Manual setup (if you prefer not to use Make)

### Backend

```bash
cd backend
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

---

## Providers

Set `PROVIDER` before starting the backend. Only `local` exposes attention weights — all API providers stream tokens but hide the heatmap/layer scrubber since no public API returns raw attention.

### Local (default) — real attention visualization

```bash
# primary model (Qwen2-1.5B, ~3 GB)
uvicorn main:app --reload --port 8000

# smaller fallback (Qwen2-0.5B, ~1 GB)
FALLBACK=1 uvicorn main:app --reload --port 8000

# any HF model that supports output_attentions=True
MODEL_ID=mistralai/Mistral-7B-v0.1 uvicorn main:app --reload --port 8000
```

### OpenAI

```bash
PROVIDER=openai OPENAI_API_KEY=sk-... uvicorn main:app --reload --port 8000
PROVIDER=openai MODEL_ID=gpt-4o OPENAI_API_KEY=sk-... uvicorn main:app --reload --port 8000
```

Default model: `gpt-4o-mini`.

### OpenRouter

```bash
PROVIDER=openrouter OPENROUTER_API_KEY=sk-or-... uvicorn main:app --reload --port 8000
PROVIDER=openrouter MODEL_ID=anthropic/claude-3.5-sonnet OPENROUTER_API_KEY=sk-or-... uvicorn main:app --reload --port 8000
```

Default model: `openai/gpt-4o-mini`. Full list at [openrouter.ai/models](https://openrouter.ai/models).

### Anthropic (Claude)

```bash
PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-... uvicorn main:app --reload --port 8000
PROVIDER=anthropic MODEL_ID=claude-opus-4-5 ANTHROPIC_API_KEY=sk-ant-... uvicorn main:app --reload --port 8000
```

Default model: `claude-3-5-haiku-20241022`.

### Any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM…)

```bash
# Ollama
PROVIDER=custom OPENAI_BASE_URL=http://localhost:11434/v1 MODEL_ID=llama3.2 OPENAI_API_KEY=ollama uvicorn main:app --reload --port 8000

# LM Studio
PROVIDER=custom OPENAI_BASE_URL=http://localhost:1234/v1 MODEL_ID=local-model OPENAI_API_KEY=lm-studio uvicorn main:app --reload --port 8000
```

---

## Performance (M4 Pro, float32)

| Model | Memory | Speed |
|-------|--------|-------|
| Qwen2-1.5B-Instruct | ~6 GB | ~15–25 tok/s |
| Qwen2-0.5B-Instruct | ~2 GB | ~40–60 tok/s |

Use the **speed throttle** (0.5× / 1× / 2× / max) to slow down playback — the buffer smooths out generation bursts so the animation stays readable.

---

## Example prompts

These four prompts are preloaded in the app's prompt library. Each highlights a different attention phenomenon.

### "The capital of France is"
Watch late layers (20+) collapse almost all attention onto the token **"France"** when predicting "Paris". Early layers spread broadly; late layers pinpoint the relevant entity.

### "She opened the door and found her keys. She picked them up and"
**Coreference resolution.** When the model generates the continuation, the attention bar under **"keys"** spikes — the model correctly resolves "them" across a sentence boundary.

### "The lawyer argued that the doctor was wrong because"
**Long-range subject tracking.** Attention patterns reveal how the model keeps track of which agent ("the lawyer" vs "the doctor") is responsible for each clause.

### "1, 1, 2, 3, 5, 8,"
**Pattern completion.** Each new Fibonacci number attends back to its two predecessors. Look for structured diagonal bands in the heatmap.

---

## How attention extraction works

At each generation step the backend runs a single forward pass with `output_attentions=True` and `use_cache=True`:

- **Step 0** (full prompt): attention tensors are shape `(1, heads, prompt_len, prompt_len)`. We index `[:, :, -1, :]` — the last query position — to get the attention pattern for the token being predicted.
- **Step 1+** (one new token with KV cache): shape is `(1, heads, 1, seq_len)`. The only query position is already the last, so `[:, :, -1, :]` is consistent.

All 28 layers are extracted and cached server-side at every step. The frontend receives only the requested layer's data in the SSE stream, but can fetch any other layer from `/layers?session_id=…&step=…` without re-running inference.

Why `float32`? `float16` silently overflows in MPS's eager attention softmax, producing NaN for all attention weights and corrupting the logits. `float32` adds ~3 GB memory but is numerically stable on Apple Silicon.

---

## Architecture

```
attention-rollout/
├── backend/
│   ├── model.py          load_model(), generate_with_attention()
│   ├── cache.py          in-memory {session_id → {step → {layer → weights}}}
│   ├── main.py           FastAPI app
│   │                       POST /generate  → SSE token stream
│   │                       GET  /layers    → cached attention for any layer/step
│   │                       GET  /model_info
│   │                       GET  /health
│   └── requirements.txt
│
├── frontend/
│   └── src/
│       ├── App.jsx               root layout + state orchestration
│       ├── hooks/
│       │   ├── useSSEStream.js   SSE client, speed-controlled drain buffer, retry
│       │   └── useAttention.js   attention state, per-layer cache, entropy
│       ├── components/
│       │   ├── TokenStream.jsx   token chips + attention bars
│       │   ├── AttentionHeatmap.jsx  2D heatmap, D3 color scale, tooltip
│       │   ├── LayerScrubber.jsx     layer slider + entropy sparkline + play
│       │   ├── Controls.jsx          speed, head selector, max tokens, stop/clear
│       │   └── PromptLibrary.jsx     4 example prompts
│       └── utils/
│           └── colorScale.js     D3 YlOrRd scale + layer depth color ramp
│
├── Makefile
├── LICENSE
└── README.md
```

**Data flow:**

```
User types prompt
      │
      ▼
POST /generate  (SSE)
      │
      ▼
generate_with_attention()
  • forward pass per token
  • extract attn[:,:,-1,:] for all 28 layers
  • cache to attention_cache[session_id][step]
  • stream requested layer via SSE
      │
      ▼
useSSEStream  →  buffer  →  drain at speed setting
      │
      ▼
useAttention.ingestEvent()
  • appends token
  • stores attention in Map<step, {avg, per_head}>
  • computes per-layer entropy
      │
      ▼
TokenStream + AttentionHeatmap + LayerScrubber re-render
```

---

## Keyboard shortcuts

| Input | Action |
|-------|--------|
| `⌘↵` in prompt box | Generate |
| Click token chip | Scrub heatmap to that generation step |
| Click heatmap cell | Freeze view at that (step, source token) pair |
| ▶ on layer scrubber | Animate through all 28 layers at 200 ms/layer |

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `PROVIDER` | `local` | `local` \| `openai` \| `openrouter` \| `anthropic` \| `custom` |
| `MODEL_ID` | _(per-provider)_ | Any model string for the chosen provider |
| `FALLBACK` | `0` | Set to `1` to use Qwen2-0.5B (local only) |
| `OPENAI_API_KEY` | — | Required for `openai` and `custom` providers |
| `OPENROUTER_API_KEY` | — | Required for `openrouter` |
| `ANTHROPIC_API_KEY` | — | Required for `anthropic` |
| `OPENAI_BASE_URL` | — | Custom base URL for `custom` provider |

UI controls (not env vars):

| Control | Default | Description |
|---------|---------|-------------|
| Max tokens | 80 | Tokens to generate (10–300) |
| Speed | 1× | Frontend drain rate (0.5× / 1× / 2× / max) |
| Layer | middle | Which layer's attention to stream (local only) |
| Head | averaged | Individual head or mean (local only) |

---

## Troubleshooting

**MPS out of memory**
Switch to the smaller model: `FALLBACK=1 make run-backend`

**All attention values are NaN**
The model must be loaded in `float32` on MPS. Do not change `dtype=torch.float32` in `model.py`.

**CORS error in browser**
Make sure the Vite dev server runs on port 5173. The CORS allow-list in `main.py` covers exactly `http://localhost:5173`.

**Backend loads but generates wrong tokens (all `!`)**
Same root cause as NaN attention — float16 overflow. Ensure `dtype=torch.float32`.

**`torch_dtype` deprecation warning on startup**
Harmless. It will be resolved in a future `transformers` release.

---

## Contributing

Pull requests are welcome. A few ground rules:

- Keep the stack the same (FastAPI + React + no cloud APIs)
- All inference must run locally on MPS — no CUDA, no API calls
- New features should degrade gracefully when generation hasn't started yet
- No new dependencies without a good reason

Ideas worth contributing:
- Attention rollout computation (multiply attention matrices across layers)
- Export heatmap as PNG
- Support for other local models (any HF model with `output_attentions=True`)
- Token probability distribution visualization alongside attention

---

## License

MIT — see [LICENSE](LICENSE).
