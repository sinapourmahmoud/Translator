# 🇬🇧 English → Italian 🇮🇹 Translator

A Transformer built **from scratch in PyTorch** and trained to translate English into Italian, with a minimal Next.js web UI and a one-command Docker setup.

The model is the encoder–decoder architecture from [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), implemented by hand (embeddings, positional encoding, multi-head attention, layer norm, encoder/decoder stacks). No pretrained weights and no `nn.Transformer`. It was trained on ~960k sentence pairs on a single 6 GB laptop GPU.

| 🇬🇧 English | 🇮🇹 Italiano |
|---|---|
| Can you help me find my keys? | Puoi aiutarmi a trovare le mie chiavi? |
| We will meet tomorrow morning at the station. | Ci incontreremo domani mattina alla stazione. |
| It was raining all night, so we stayed at home. | Stava piovendo tutta la notte, quindi siamo stati a casa. |

---

## Contents

- [Quick start (Docker)](#quick-start-docker)
- [Results](#results)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Running locally without Docker](#running-locally-without-docker)
- [Training](#training)
- [Evaluation](#evaluation)
- [API](#api)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)

---

## Quick start (Docker)

All you need is Docker with Compose. **No training required**: the trained model (275 MB) is downloaded automatically from the [v1.0 release](https://github.com/sinapourmahmoud/Translator/releases/tag/v1.0) during the build.

```bash
git clone https://github.com/sinapourmahmoud/Translator.git
cd Translator
docker compose up -d
```

Open **http://localhost:3000**, type English, press **Translate** (or `Ctrl + Enter`).

The first run builds the images (downloads PyTorch and the model), which takes a few minutes depending on your connection. Later starts take seconds.

| Command | What it does |
|---|---|
| `docker compose up -d --build` | Build and start (rebuild after code changes) |
| `docker compose down` | Stop and remove the containers |
| `docker compose logs -f api` | Follow the model server logs |

Two containers are started:

| Service | Port | Image | Description |
|---|---|---|---|
| `api` | 8000 | ~2 GB | FastAPI + PyTorch (CPU), model weights (from the release) and tokenizers baked in |
| `web` | 3000 | ~300 MB | Next.js UI; forwards requests to `api` |

Translation runs on **CPU** inside Docker (~0.2 s per sentence), so no GPU is needed.

**GPU (optional).** Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

**Using your own trained weights.** The image downloads the release model by default. To bake in a model you trained yourself, upload it somewhere reachable (e.g. your own GitHub release) and pass its URL and SHA-256 checksum:

```bash
docker compose build \
  --build-arg WEIGHTS_URL=https://example.com/my-averaged.pt \
  --build-arg WEIGHTS_SHA256=$(sha256sum opus100_weights/averaged.pt | cut -d' ' -f1)
```

---

## Results

BLEU on 500 sentences from the held-out **opus-100 test split** (never seen during training):

| Decoding | BLEU |
|---|---|
| Last epoch, greedy | 26.7 |
| Last epoch, beam search (k=5) | 27.9 |
| **Average of last 5 epochs, beam search** *(default)* | **28.2** |

Validation BLEU during training (greedy, 500 sentences):

| Epoch | 0 | 1 | 2 | 4 | 6 | 10 | 17 | 19 |
|---|---|---|---|---|---|---|---|---|
| BLEU | 6.0 | 18.2 | 21.9 | 24.6 | 26.4 | 27.8 | 28.4 | 27.7 |

Quality plateaus around epoch 10; validation loss stays flat, so the model does not overfit.

<details>
<summary>History: the first version (opus_books)</summary>

The first model was trained on `opus_books`: 32k sentence pairs from 19th-century novels, with a word-level tokenizer and fixed 350-token padding. It translated literary sentences reasonably but failed on everyday language (e.g. *"Can you help me find my keys?"* → *"Potete lasciarmi la mia malata?"*). Moving to a 30× larger modern dataset, a subword tokenizer and a better training loop fixed that.
</details>

---

## How it works

```
                 ┌──────────────┐  POST /api/translate  ┌──────────────┐  POST /translate  ┌───────────────────┐
  Browser  ───▶  │ Next.js UI   │ ────────────────────▶ │ Next.js      │ ────────────────▶ │ FastAPI           │
                 │ (translator) │                       │ route handler│                   │ Translator        │
                 └──────────────┘                       └──────────────┘                   │  └ Transformer    │
                                                                                           └───────────────────┘
```

### Model (`model.py`)

| | |
|---|---|
| Architecture | Encoder–decoder Transformer, pre-norm residual blocks |
| Layers | 6 encoder + 6 decoder |
| `d_model` / heads / `d_ff` | 512 / 8 / 2048 |
| Parameters | 68.7 M |
| Positional encoding | Sinusoidal |
| Initialization | Xavier uniform |

### Data

- **Dataset:** [`Helsinki-NLP/opus-100`](https://huggingface.co/datasets/Helsinki-NLP/opus-100) `en-it`: 1M pairs of modern text (subtitles, EU Parliament, web), with separate validation and test splits.
- **Cleaning:** empty pairs, untranslated copies, pairs over 128 tokens, and badly aligned pairs (one side much longer than the other) are removed → **961,617** training pairs.
- **Tokenizer:** one BPE tokenizer per language (16k vocab, NFKC normalization, Metaspace). Unknown words are split into known subwords instead of becoming `[UNK]` (`Smartphone` → `▁Sm` `art` `phone`).

### Training (`train.py`)

| Technique | Why |
|---|---|
| **Token-based batching** (`TokenBatchSampler`) | Sentences of similar length are grouped and padded only to the longest in the batch, so almost no compute is spent on padding |
| **bf16 mixed precision** | ~2× faster and less memory on modern NVIDIA GPUs |
| **Warmup + inverse-sqrt LR schedule** | The schedule from the original paper: linear warmup for 4,000 steps to 5e-4, then decay |
| **Gradient accumulation** (×2) | ~6,000 tokens per update while fitting in 6 GB |
| **Gradient clipping** (1.0) | Prevents unstable updates from outlier batches |
| **Label smoothing** (0.1) | Better-calibrated predictions |
| **Validation every epoch** | Validation loss + BLEU on real translations, logged to TensorBoard |
| **Resumable checkpoints** | Model, optimizer and scheduler state saved every epoch |

### Inference (`translate.py`)

- **Beam search** (k=5) with a length penalty, instead of picking one word at a time.
- **No-repeat trigram** blocking to avoid stutters like *"uscì e uscì"*.
- **Checkpoint averaging** (`average_checkpoints.py`): the weights of the last 5 epochs are averaged into `averaged.pt`, a small free quality boost.

---

## Project structure

```
.
├── model.py                  # Transformer implementation (from scratch)
├── dataset.py                # Dataset, batch collation + masks, token-based batch sampler
├── config.py                 # All hyperparameters and paths
├── train.py                  # Tokenizers, data pipeline, training loop, validation
├── translate.py              # Translator: beam search / greedy decoding (also a CLI)
├── average_checkpoints.py    # Average the last N epoch checkpoints
├── evaluate.py               # BLEU on the opus-100 test split
├── server.py                 # FastAPI server (POST /translate, GET /health)
├── tokenizer_opus100_*.json  # Trained BPE tokenizers (en, it)
├── requirements.txt          # Full environment (training)
├── requirements-serve.txt    # Minimal serving dependencies (Docker)
├── Dockerfile                # API image
├── docker-compose.yml        # api + web
├── docker-compose.gpu.yml    # Optional GPU override
└── web/                      # Next.js UI
    ├── app/page.tsx
    ├── app/translator.tsx    # Input / output panels
    ├── app/api/translate/route.ts   # Forwards to the Python API
    └── Dockerfile
```

Generated locally and ignored by git: `opus100_weights/` (checkpoints), `runs/` (TensorBoard logs), `.venv/`.

> `tokenizer_en.json` / `tokenizer_it.json` belong to the first (opus_books) model and are kept for reference only.

---

## Running locally without Docker

**Requirements:** Python 3.14, Node.js 20.9+, and an NVIDIA GPU for training (inference also works on CPU).

To use the trained model without training it yourself, download it from the release:

```bash
mkdir -p opus100_weights
curl -L -o opus100_weights/averaged.pt \
  https://github.com/sinapourmahmoud/Translator/releases/download/v1.0/averaged.pt
```

```bash
# Python environment
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -r requirements.txt

# Web dependencies
cd web && npm install && cd ..
```

Run the two parts in separate terminals:

```bash
# Terminal 1: model API on http://127.0.0.1:8000
python server.py

# Terminal 2: web UI on http://localhost:3000
cd web && npm run dev
```

Or translate from the command line:

```bash
python translate.py "Where are you going?"     # one sentence
python translate.py                            # interactive mode
```

---

## Training

```bash
python train.py
```

- Downloads opus-100 and trains the BPE tokenizers on the first run (cached afterwards).
- Each epoch takes **~11 minutes** on an RTX 4050 Laptop GPU (6 GB); 20 epochs ≈ 4 hours.
- After every epoch it prints validation loss, BLEU and three example translations, and saves `opus100_weights/tmodel_XX.pt` (~825 MB each).
- **Stop with `Ctrl + C` at any time**; running `python train.py` again resumes from the last saved epoch (`"preload": "latest"`).

Watch training live:

```bash
tensorboard --logdir runs/opus100      # http://localhost:6006
```

When training is finished, create the averaged checkpoint used by the server and Docker image:

```bash
python average_checkpoints.py          # last 5 epochs → opus100_weights/averaged.pt
python average_checkpoints.py 12 15 19 # or pick specific epochs
```

---

## Evaluation

```bash
python evaluate.py          # 500 test sentences (default)
python evaluate.py 2000     # the full test split
```

Compares greedy decoding, beam search and the averaged checkpoint, then translates a set of everyday example sentences.

---

## API

The FastAPI server listens on port 8000. Interactive docs: http://localhost:8000/docs

**`POST /translate`**

```bash
curl -X POST http://localhost:8000/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "I forgot my password again."}'
```

```json
{
  "translation": "Ho dimenticato di nuovo la mia password.",
  "source_lang": "en",
  "target_lang": "it"
}
```

`text` is limited to 2,000 characters.

**`GET /health`**

```json
{ "status": "ok", "weights": "opus100_weights/averaged.pt", "device": "cpu" }
```

The web UI calls its own `/api/translate` route, which forwards to the URL in the `TRANSLATOR_API_URL` environment variable (default `http://127.0.0.1:8000`; `http://api:8000` in Docker).

---

## Configuration

Everything is in `config.py`:

| Key | Default | Meaning |
|---|---|---|
| `dataset` | `Helsinki-NLP/opus-100` | Hugging Face dataset |
| `lang_src` / `lang_tar` | `en` / `it` | Language pair |
| `seq_len` | 128 | Max tokens per sentence (longer pairs are dropped) |
| `vocab_size` | 16000 | BPE vocabulary per language |
| `max_tokens` | 3000 | Tokens per batch |
| `grad_accum_steps` | 2 | Batches per optimizer update |
| `num_epochs` | 20 | Training epochs |
| `lr` | 5e-4 | Peak learning rate |
| `warmup_steps` | 4000 | Linear warmup steps |
| `d_model` | 512 | Model width |
| `preload` | `latest` | Resume from the latest checkpoint (`None` = from scratch, `"07"` = a specific epoch) |

If you run out of GPU memory, lower `max_tokens` and raise `grad_accum_steps` so their product stays about the same.

---

## Limitations

- **Short, everyday sentences work best.** Long sentences with several clauses, idioms, and technical vocabulary produce more errors.
- **Subtitle style.** Much of the training data comes from subtitles, which often write accents as apostrophes, so you may see `caffe'` or `piu'` instead of `caffè` / `più`.
- **Tense and idioms.** Constructions that differ between the languages can be wrong (e.g. *"I have been studying Italian for two years"* → *"Ho studiato italiano da due anni"* instead of *"Studio italiano da due anni"*).
- **One direction only:** English → Italian.

---

## Troubleshooting

**`ValueError: Unknown scheme for proxy URL 'socks://…'`**
A `socks://` `ALL_PROXY` setting isn't supported by the Hugging Face HTTP client. `train.py` and `evaluate.py` drop it automatically; for other scripts run `env -u ALL_PROXY -u all_proxy python …`.

**`CUDA out of memory` during training**
Lower `max_tokens` in `config.py` (e.g. 2000) and raise `grad_accum_steps` (e.g. 3).

**`FileNotFoundError: No trained weights found`** (running without Docker)
Download `averaged.pt` from the [release](https://github.com/sinapourmahmoud/Translator/releases/tag/v1.0) into `opus100_weights/` (see [Running locally](#running-locally-without-docker)), or train your own. The server prefers `averaged.pt` and falls back to the latest `tmodel_XX.pt`.

**The UI says the translator server is not reachable**
Start `python server.py` (local) or check `docker compose ps` / `docker compose logs api` (Docker).

**Port 3000 or 8000 already in use**
The Docker containers and the local dev servers use the same ports; stop one with `docker compose down` or `Ctrl + C`.

**Docker build is slow the first time**
The API image downloads PyTorch (~200 MB). The layer is cached, so later builds after code changes take seconds.
