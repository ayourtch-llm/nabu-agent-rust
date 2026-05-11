# nabu-agent voice loop — architecture and setup

This document describes the full-duplex voice loop built around `nabu-agent-rust`. It is a **complete reconstruction guide**: a future user with only this file in hand can obtain the source, fetch the models, build the binaries, and bring the full system back up from cold.

## Overview

A push-to-talk-free voice loop. The Mac captures microphone audio and streams it to a CUDA box running streaming ASR. Transcribed utterances are sent over UDP to the agent on the Mac, which calls an OpenAI-compatible LLM (currently DeepSeek V4 Flash on the box) and streams the assistant reply one sentence per UDP datagram to `speak-server`. `speak-server` synthesizes each sentence with Kokoro TTS, plays it on the Mac speakers, and paces a copy of the same audio back to the box as an AEC reference signal so the ASR can subtract the speaker output from the next mic frame.

```
                  Mac (192.168.0.175)                                   Box (192.168.0.192)
  +----------------------------------------------------+      +-----------------------------------+
  |                                                    |      |                                   |
  |   mic ──► udp_mic_send ──UDP f32 PCM──────────────────────►  transcribe_live  (CUDA + AEC)    |
  |                                                    |      |        │                          |
  |                                                    |      |        │ text (UTF-8/datagram)    |
  |                                  ┌─────────────────────────────────┘                          |
  |                                  ▼                 |      |                                   |
  |                          nabu-agent-rust  ─── HTTP /v1/chat/completions ──►  LLM (ds4.c :8000)|
  |                                  │                 |      |                                   |
  |                                  │ sentences + [FLUSH] (UDP)                                  |
  |                                  ▼                 |      |                                   |
  |                          speak-server ──► cpal ──► speakers                                   |
  |                                  │                 |      |                                   |
  |                                  └─UDP f32 PCM (50 pkt/s)─────────────► reference listener    |
  |                                                    |      |                                   |
  +----------------------------------------------------+      +-----------------------------------+
```

A side channel on `speak-server` HTTP (port 9878) exposes `/calibrate` (used by `transcribe_live --calibrate-url` at startup to lock AEC delay/gain) and `/flush` (legacy out-of-band queue flush, now superseded by the in-band `[FLUSH]` UDP sentinel).

## Prerequisites

Before any clone or build, the host machines must satisfy these baselines.

### Hardware

- **Mac (TTS + agent + mic capture).** Apple Silicon. The running setup is an M1; later M-series should be fine. Intel Macs are untested but candle's CPU path is portable. ~8 GB free disk for repos+models.
- **Linux box (ASR + LLM).** Must have an NVIDIA CUDA-capable GPU. The running setup is a Grace ARM + Blackwell box at `192.168.0.192` on LAN (also reachable as `gx10-96b6` over Tailscale — but **use the LAN address** for streaming; Tailscale latency breaks real-time pacing). Any reasonably modern x86_64 + NVIDIA GPU box should work. ~15 GB free disk for repos+models+LLM weights.

### Operating systems

- **Mac:** macOS Darwin 24+ (Sonoma / Sequoia). Older releases may work; not validated.
- **Box:** Debian or Ubuntu (running setup uses recent Debian on ARM). Other distros should work — only the apt package names need adapting.

### Network

- Both machines on the same LAN.
- Box reachable from Mac on **UDP ports 9998, 9999** (audio paths) and **TCP port 8000** (LLM HTTP).
- Mac reachable from box on **UDP ports 9876, 9877** and **TCP port 9878** (speak-server HTTP control plane).
- Mac firewall: macOS will prompt the first time each newly-built binary tries to open a socket. Acknowledge the popups.

### Audio devices (Mac only)

- Any cpal-compatible input + output device. Built-in mic + built-in speakers work, but acoustic AEC degrades during long monologues (see Known limitations).
- Recommended for hands-free use: directional USB mic + headphones (or external speaker that does not feed back into the mic).
- Sample rate is fixed at 16 kHz mono in the pipeline; cpal resamples internally.

### Software baseline

- **Rust stable** via `rustup` (running setup uses recent stable; 1.75+ should be sufficient).
- **git**, **ssh**, **curl**, **tar**, **python3** with `torch` and `safetensors` (needed once for weight conversion on both repos).
- **System packages**: see the Build section for per-platform `apt`/`brew` dependencies.

## Obtain source code

Three repos make up the loop. Conventional path is `~/rust/<name>`. The agent repo is **local-only** — there is no public remote — so a fresh reconstruction must come from a tarball / copy of an existing checkout (or, if you are reading this file from inside that checkout, the source is already in your hands).

| Repo | Origin | Notes |
|---|---|---|
| `kokoro-tts` | `git@github.com:ayourtch-llm/kokoro-tts.git` | TTS model + `speak-server`. |
| `nemotron-speech` | `git@github.com:ayourtch-llm/nemotron-speech.git` | Streaming ASR, `transcribe_live`, `udp_mic_send`, AEC kernels. |
| `nabu-agent-rust` | **no remote — local only** | Agent. Reconstruction requires obtaining a tarball/copy from the original author. If a fresh instance is reading this from the repo itself, the source is already in hand. |

```bash
mkdir -p ~/rust && cd ~/rust
git clone git@github.com:ayourtch-llm/kokoro-tts.git
git clone git@github.com:ayourtch-llm/nemotron-speech.git
# nabu-agent-rust: copy/tarball from existing checkout, e.g.
#   rsync -a old-machine:~/rust/nabu-agent-rust/ ~/rust/nabu-agent-rust/
```

`nemotron-speech` is cloned on **both** machines (Mac uses `udp_mic_send`; box uses `transcribe_live`). `kokoro-tts` is cloned only on the Mac. `nabu-agent-rust` is cloned only on the Mac.

When pulling updates later: `kokoro-tts` and `nemotron-speech` track origin/main. `nabu-agent-rust` has no remote — `git pull` will fail and that is expected. Preserve local commits.

## Obtain model artifacts

Three model bundles must be in place before launch. Sizes are approximate.

### ASR model (`nemotron-speech`, on the box)

Files land in `~/rust/nemotron-speech/models/`:

| File | Approx. size | Purpose |
|---|---|---|
| `nemotron-speech-streaming-en-0.6b.nemo` | ~2.4 GB | Original NVIDIA NeMo tarball. Source of truth. |
| `nemotron-speech-streaming-en-0.6b.safetensors` | ~2.3 GB | Converted weights consumed by `transcribe_live --st`. |
| `tokenizer.model` | ~250 KB | SentencePiece tokenizer consumed by `--tok`. |
| `extracted/` | ~5 GB | Intermediate untar of the .nemo (kept for re-derivation). |

Origin: NVIDIA's [`nvidia/nemotron-speech-streaming-en-0.6b`](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) on Hugging Face. The repo ships an idempotent download+extract+convert script at `tools/get_model.sh`. Re-running is safe — each step skips if its output already exists.

```bash
cd ~/rust/nemotron-speech
# Python prerequisites (one-time, on the box):
python3 -m pip install torch safetensors
# Then:
bash tools/get_model.sh
```

What the script does (read it for receipts):
1. Verifies `curl`, `tar`, `python3`, and Python `torch` + `safetensors` are present.
2. Downloads `nemotron-speech-streaming-en-0.6b.nemo` from `https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b/resolve/main/...` (no HF login required for this model).
3. Untars `.nemo` into `models/extracted/`.
4. Runs `tools/convert_nemo.py --ckpt models/extracted/model_weights.ckpt --out models/nemotron-speech-streaming-en-0.6b.safetensors`.
5. Copies the SentencePiece `*tokenizer.model` out of `extracted/` to `models/tokenizer.model`.

The script is `set -euo pipefail`-strict and prints `==>` / `✓` markers per step. It does **not** require `huggingface-cli`; plain `curl` is used.

### TTS models (`kokoro-tts`, on the Mac)

Files land in `~/rust/kokoro-tts/models/`:

| File | Approx. size | Purpose |
|---|---|---|
| `kokoro-v1_0.pth` | ~312 MB | Original PyTorch checkpoint. |
| `model.safetensors` | ~312 MB | Converted weights consumed by `speak-server`. |
| `config.json` | ~2.3 KB | Model config. |
| `voices/af_heart.pt` | ~520 KB | Default reference voice (PyTorch). |
| `voices/af_heart.safetensors` | ~520 KB | Converted default voice. |

Origin: [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) on Hugging Face. The repo ships two binaries / scripts:

**Recipe A — built-in Rust downloader (preferred).** From `~/rust/kokoro-tts`:

```bash
# 1. Fetch the three files (config.json + kokoro-v1_0.pth + voices/af_heart.pt)
cargo run --release --bin download-model

# 2. Convert .pth → safetensors (one-time)
python3 -m pip install torch safetensors huggingface_hub
python3 scripts/convert_weights.py --input ./models --output ./models
```

`download-model` hardcodes `REPO_ID = "hexgrad/Kokoro-82M"` and pulls via the `hf-hub` crate. `convert_weights.py` converts both `kokoro-v1_0.pth → model.safetensors` and `voices/af_heart.pt → voices/af_heart.safetensors`.

**Recipe B — `curl` fallback.** If the Rust hf-hub crate hits macOS TLS handshake issues (a known problem in some sandboxed envs), the kokoro-tts README documents direct downloads:

```bash
mkdir -p ~/rust/kokoro-tts/models/voices
cd ~/rust/kokoro-tts
curl -sSL -o models/config.json     "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/config.json"
curl -sSL -o models/kokoro-v1_0.pth "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/kokoro-v1_0.pth"
curl -sSL -o models/voices/af_heart.pt "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/voices/af_heart.pt"
python3 scripts/convert_weights.py --input ./models --output ./models
```

Additional voices (e.g. `af_bella.pt`) live alongside `af_heart.pt` in the upstream HF repo and are wired the same way (download → re-run `convert_weights.py` → pass `--voice models/voices/<name>.safetensors` to `speak` / `speak-server`).

### LLM model + inference engine (on the box)

The running backend is the **`ds4-server`** binary serving a quantized **DeepSeek V4 Flash** GGUF.

| Asset | Path on box (fresh build) | Approx. size |
|---|---|---|
| Server binary | `~/ds4/ds4-server` | (custom binary, build from source) |
| Model weights | `~/ds4/gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf` | (~100 GB-class, Q2 IQ2XXS quant) |

The server advertises engine id `ds4.c` and model id `deepseek-v4-flash` at `GET /v1/models`. See the **LLM backend** section below for endpoint quirks.

**Source repo:** [`github.com/antirez/ds4`](https://github.com/antirez/ds4). `ds4` is a **single-model** inference engine: it supports only DeepSeek V4 Flash and is deliberately not a generic GGUF runtime. The implementation is hand-rolled for this one model with Metal kernels on macOS and CUDA kernels on Linux, and emphasizes a compressed KV cache with disk persistence (the `--kv-disk-dir` / `--kv-disk-space-mb` flags in the bring-up command below).

**Build recipe (one-time, on the box):**

```bash
cd ~ && git clone https://github.com/antirez/ds4.git
cd ds4
make                          # auto-picks CUDA on Linux, Metal on macOS;
                              # use `make cpu` for CPU-only Linux
./download_model.sh q2        # Q2 quant, fits ~128 GB RAM boxes — matches Andrew's running setup
# Result: binary at ~/ds4/ds4-server, weights at ~/ds4/gguf/DeepSeek-V4-Flash-...gguf
```

No autogen / cmake — plain `make`. CUDA toolkit (nvcc + matching driver) is already required for `transcribe_live --features cuda`; ds4's CUDA build uses the same toolchain and adds no new system deps beyond the Build-section list.

**Model variants** (`download_model.sh` arg):

| Arg | RAM footprint | Notes |
|---|---|---|
| `q2` | ~128 GB | Q2 IQ2XXS quant. Andrew's running setup. |
| `q4` | ≥256 GB | Q4 quant, higher quality, needs a bigger box. |
| `mtp` | extra | Optional speculative-decoding weights, on top of q2 or q4. |

Source on Hugging Face: [`antirez/deepseek-v4-gguf`](https://huggingface.co/antirez/deepseek-v4-gguf). Public files; no HF auth required (a token is supported for higher pull rate limits but optional).

**Note on layout drift.** Andrew's running box uses a flattened layout (`~/ds4-server`, `~/gguf/...`) inherited from an earlier manual install. A fresh build per the recipe above lives at `~/ds4/` and is launched from there: `cd ~/ds4 && ./ds4-server -m gguf/<file>.gguf ...`. Both work; the **Bring-up procedure** step 1 below documents the fresh-build path. The exact GGUF filename will match whatever `download_model.sh q2` produces — if it differs from the literal name above in newer ds4 versions, `ls gguf/` to see.

**Substitution path.** With ds4 now documented, the loop is no longer blocked on this engine for reconstruction. The `--llm-url` flag on the agent still lets you swap to any OpenAI-compatible HTTP server (Qwen3 instruct via `llama-server`, vLLM, etc.) — useful for portability, for boxes smaller than ~128 GB RAM that cannot host the Q2 quant, or for backends without the visible-CoT latency cost (see Known limitations). See the LLM backend section for which fields the agent sends and which the alternative backend must tolerate.

## Components

| Repo | Path | Owns | Key binary |
|---|---|---|---|
| `kokoro-tts` | `~/rust/kokoro-tts` | Kokoro TTS model, audio output, paced reference UDP send, HTTP control plane | `speak-server` |
| `nemotron-speech` | `~/rust/nemotron-speech` | Streaming ASR, AEC kernels (spectral, NLMS, WebRTC AEC3), calibration POST, mic capture | `transcribe_live`, `udp_mic_send` |
| `nabu-agent-rust` | `~/rust/nabu-agent-rust` | Agent main loop, LLM HTTP, sentence streaming, echo dedup, `[FLUSH]` emission, MCP tool calling | `nabu-agent-rust` |

`nabu-agent-rust` is **local only** — no git remote. Preserve local commits when pulling the other two.

## Network layout

### Mac (`192.168.0.175`)

| Port | Proto | Owner | Purpose |
|---|---|---|---|
| 9876 | UDP | `nabu-agent-rust` | ASR utterance text from box |
| 9877 | UDP | `speak-server` | TTS sentences from agent (and `[FLUSH]` sentinels) |
| 9878 | TCP/HTTP | `speak-server` | Control plane: `POST /calibrate`, `POST /flush` |

### Box (`192.168.0.192` LAN, `gx10-96b6` Tailscale)

| Port | Proto | Owner | Purpose |
|---|---|---|---|
| 9998 | UDP | `transcribe_live` | Reference audio (speaker echo) from `speak-server` |
| 9999 | UDP | `transcribe_live` | Mic audio from Mac `udp_mic_send` |
| 8000 | TCP/HTTP | LLM inference server (ds4.c) | `/v1/chat/completions`, `/v1/models` |

Use **LAN IPs** for the UDP paths. Tailscale adds enough latency to break real-time pacing.

## Wire formats

### Audio (PCM datagrams)

| Path | Bind | Format |
|---|---|---|
| Mac mic → box | UDP `192.168.0.192:9999` | 16 kHz f32-LE mono PCM, 320 samples (1280 bytes) per datagram |
| `speak-server` → box (reference) | UDP `192.168.0.192:9998` | Same: 16 kHz f32-LE mono PCM, 320 samples per datagram, paced at 50 pkt/s by the cpal output callback |

Pacing matters for the reference stream: bursty sends desynchronize AEC. `speak-server` drives the send from its playback callback so the wall-clock rate is real-time by construction.

### Text (UTF-8 datagrams)

| Path | Bind | Format |
|---|---|---|
| Box ASR → agent | UDP `192.168.0.175:9876` | One coalesced utterance per datagram, UTF-8 |
| Agent → `speak-server` | UDP `127.0.0.1:9877` | One sentence per datagram, UTF-8. Exact text `[FLUSH]` is a sentinel that drops the playback queue + synthesis pipeline + UDP socket backlog atomically. |

The `[FLUSH]` sentinel is sent on the same UDP path as sentences. Because UDP from a single sender preserves order, the flush is guaranteed to be processed strictly before the first sentence of the new turn. This avoided a race the earlier out-of-band `POST /flush` had with the just-arrived first sentence.

### HTTP control plane (speak-server, port 9878)

| Endpoint | Body | Effect |
|---|---|---|
| `POST /calibrate` | empty or `{"phrase": "..."}` | Synthesizes the phrase (default `"Recognition ready."`) and plays it through both the speaker and the reference UDP stream. Lets the AEC kernel lock delay/gain on a known clean signal. |
| `POST /flush` | empty | Drops `synthesis_rx`, playback samples, and queued UDP datagrams. Returns 200 OK `ok`. Retained as a backup channel; the agent uses the UDP sentinel instead. |

## LLM backend

Current backend: **DeepSeek V4 Flash** served by the **ds4.c** inference engine on `http://192.168.0.192:8000`. See **Obtain model artifacts → LLM model + inference engine** for binary/weights provenance.

### Endpoint shape

- `GET /v1/models` lists models and per-model `supported_parameters`.
- `POST /v1/chat/completions` is OpenAI-streaming compatible (`stream: true`, `data: {...}\n\ndata: [DONE]\n\n`).

### `/v1/models` advertised today

```json
{
  "id": "deepseek-v4-flash",
  "object": "model",
  "owned_by": "ds4.c",
  "context_length": 256000,
  "top_provider": {
    "context_length": 256000,
    "max_completion_tokens": 256000,
    "is_moderated": false
  },
  "supported_parameters": [
    "tools", "tool_choice", "max_tokens", "temperature",
    "top_p", "top_k", "min_p", "stop", "seed", "stream",
    "reasoning_effort"
  ]
}
```

### `reasoning_effort` quirks (validated against ds4.c on 2026-05-06)

- Advertised in `supported_parameters`.
- Accepted values: `"low"`, `"medium"`, `"high"`.
- **Rejected** with HTTP 400 `invalid JSON request`: `"minimal"`, `"0"`.
- Pass `--reasoning-effort none` to omit the field entirely (for backends that do not understand it at all).
- Default in the agent is `"low"`.

### Visible reasoning

DeepSeek V4 Flash emits its chain-of-thought **inline in the assistant `content`**, not in a separate `<think>` block or `reasoning_content` field. Even with `reasoning_effort: low` the user hears the reasoning preamble before the actual answer. This is a real latency cost for voice: there is no way to suppress it client-side short of post-processing the stream. Budget accordingly, or switch backends.

### `chat_template_kwargs.enable_thinking`

The agent sends `chat_template_kwargs: {"enable_thinking": <bool>}` on every request, controlled by `--enable-thinking` (default `false`). This is honoured by Qwen3 via llama.cpp/llama-server. **ds4.c ignores it.** Retained for backend portability.

### Switching backends

The backend is fully selected by `--llm-url`. Any OpenAI-compatible `/v1/chat/completions` server works (subject to the 4B-instruct model floor — see README.md). To point at a different host:

```bash
./target/release/nabu-agent-rust --llm-url http://other-host:port  ...
```

## Build

### System dependencies (one-time)

Box (Debian/Ubuntu):

```bash
sudo apt install meson libclang-dev libc6-dev linux-libc-dev build-essential pkg-config
```

Mac (Homebrew, only required if building `--features webrtc-aec` on Mac for dev/test):

```bash
brew install meson
```

`webrtc-audio-processing-sys` builds bundled C++ via meson — both Mac and box need meson when `--features webrtc-aec` is in play. On the box, the CUDA toolkit (`nvcc`, matching driver) must also be installed for `--features cuda` to compile and link.

### Cargo commands

| Component | Where | Command |
|---|---|---|
| `transcribe_live` (production, box) | `~/rust/nemotron-speech` | `cargo build --release --features cuda,webrtc-aec --bin transcribe_live` |
| `transcribe_live` (Mac dev, no GPU) | `~/rust/nemotron-speech` | `cargo build --release --bin transcribe_live` |
| `aec_check` (offline AEC validator) | `~/rust/nemotron-speech` | `cargo build --release --features webrtc-aec --bin aec_check` |
| `udp_mic_send` | `~/rust/nemotron-speech` | `cargo build --release --bin udp_mic_send` |
| `speak-server` | `~/rust/kokoro-tts` | `cargo build --release --bin speak-server` |
| `nabu-agent-rust` | `~/rust/nabu-agent-rust` | `cargo build --release --bin nabu-agent-rust` |

### Expected build times (cold cache, release mode)

- `nemotron-speech` with `cuda,webrtc-aec`: long — minutes to tens of minutes on the Grace box, dominated by candle-kernels CUDA compilation. Subsequent rebuilds are fast.
- `kokoro-tts` (`speak-server`): several minutes on Mac M1 — candle is sizable.
- `nabu-agent-rust`: under a minute on Mac M1 once `kokoro-tts` / shared deps are warmed.
- `udp_mic_send`: trivial; seconds.

## Bring-up procedure

Numbered, ordered, copy-pasteable. Each step has a verification. Order: box LLM → box `transcribe_live` → Mac `speak-server` → Mac `udp_mic_send` → Mac `nabu-agent-rust`. UDP listeners tolerate starting before senders, so order is loose, but the LLM must be reachable before the first user turn.

> Note on calibration ordering: `transcribe_live` is launched before `speak-server` in the order below. Its `--calibrate-url` POST will fail benignly until `speak-server` comes up (the calibrate is fire-and-forget at startup). The first time you actually want a calibration phrase, restart `transcribe_live` *after* `speak-server` is up, **or** hit `curl -X POST http://127.0.0.1:9878/calibrate` from the Mac.

### 1. Start LLM server on box

```bash
cd ~/ds4
./ds4-server \
  -m gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf \
  --ctx 256000 \
  --kv-disk-dir /tmp/ds4-kv \
  --kv-disk-space-mb 8192 \
  --host 0.0.0.0
```

(`gguf/` is a relative path inside `~/ds4`; the exact filename matches whatever `download_model.sh q2` placed there — `ls gguf/` if it has drifted in a newer ds4 version.)

**Verify** from the Mac:

```bash
curl http://192.168.0.192:8000/v1/models
```

Expect a JSON document with `"id": "deepseek-v4-flash"` and a `supported_parameters` list including `reasoning_effort`.

### 2. Start `transcribe_live` on box (over SSH)

```bash
cd ~/rust/nemotron-speech
RUST_LOG=info ./target/release/transcribe_live \
  --st models/nemotron-speech-streaming-en-0.6b.safetensors \
  --tok models/tokenizer.model \
  --udp-listen 0.0.0.0:9999 \
  --reference-listen 0.0.0.0:9998 \
  --calibrate-url http://192.168.0.175:9878/calibrate \
  --text-out 192.168.0.175:9876 \
  --coalesce-text \
  --aec-kernel webrtc \
  --webrtc-stream-delay-ms 50
```

Notes: `--aec-kernel` is one of `nlms` (default), `spectral`, or `webrtc` (only if built with `--features webrtc-aec`). `--webrtc-stream-delay-ms` is the AEC3 render-to-capture latency hint; 50 ms is right for Andrew's room — sweep for yours. Do not pass `--cpu` on the box; CUDA is the win.

**Verify**: log line `listening on 0.0.0.0:9999` (mic) and a separate `reference listener` line for 9998. With `--calibrate-url`, the calibration POST will be retried; expect a benign "connection refused" log if `speak-server` is not up yet.

### 3. Start `speak-server` on Mac

```bash
cd ~/rust/kokoro-tts
RUST_LOG=info ./target/release/speak-server \
  --listen 127.0.0.1:9877 \
  --http-listen 0.0.0.0:9878 \
  --reference-out 192.168.0.192:9998 \
  --save-wav-dir /tmp/tts_capture \
  --model-dir ~/rust/kokoro-tts/models \
  --verbose
```

`--save-wav-dir` is optional but useful for after-the-fact AEC debugging. `--reference-out` closes the loop with `transcribe_live`'s `--reference-listen`.

**Verify**: from another Mac shell,

```bash
curl -X POST http://127.0.0.1:9878/calibrate
```

You should hear the phrase "Recognition ready." through the Mac speakers, and `transcribe_live` on the box should log an AEC delay/gain lock within a second or two.

### 4. Start `udp_mic_send` on Mac

```bash
cd ~/rust/nemotron-speech
./target/release/udp_mic_send 192.168.0.192:9999
```

Streams the default cpal input device at 50 pkt/s of 320-sample f32-LE frames.

**Verify**: speak into the mic. `transcribe_live` on the box should log per-second AEC diagnostics with non-zero `mic_dBFS` and, after a couple of utterances, emit text on UDP 9876.

### 5. Start `nabu-agent-rust` on Mac

```bash
cd ~/rust/nabu-agent-rust
./target/release/nabu-agent-rust \
  --llm-url http://192.168.0.192:8000 \
  --asr-addr 0.0.0.0:9876 \
  --tts-out 127.0.0.1:9877 \
  --log-llm \
  --system "Reply with one sentence per line. Do not use markdown formatting (no bullets, asterisks, headers, bold or italics). Optimize for text-to-speech: keep responses concise and conversational, avoiding tables and code blocks."
```

**Verify**: startup banner shows `reasoning_effort: low` (and the model/thinking/tools fields). The agent should print `bound ASR socket on 0.0.0.0:9876` and `TTS UDP target: 127.0.0.1:9877`.

### 6. End-to-end verification

- Speak a short prompt into the mic ("Count to three.").
- On the box: `transcribe_live` logs the recognized utterance and ships it to UDP 9876.
- On the Mac: `nabu-agent-rust` with `--log-llm` dumps a `[llm-request]` line (full `messages` array) on stderr, then a `[llm-response]` line as the stream completes.
- The agent emits sentences over UDP 9877; on the very first sentence of the turn it prepends a `[FLUSH]` datagram. `speak-server` logs the flush and synthesizes each subsequent sentence.
- You hear the assistant reply through the Mac speakers.
- During playback, the reference UDP stream (`speak-server → 192.168.0.192:9998`) keeps the box's AEC from re-transcribing the assistant's voice as the next user turn.

All `nabu-agent-rust` flags:

| Flag | Default | Purpose |
|---|---|---|
| `--llm-url` | `http://localhost:8080` | OpenAI-compatible base URL (no trailing path). |
| `--model` | `local` | Sent as `model` field. ds4.c accepts anything; some backends are strict. |
| `--system` | (none) | Initial system prompt. |
| `--max-tokens` | `1024` | Per-turn cap. |
| `--temperature` | `0.7` | |
| `--enable-thinking` | `false` | Sends `chat_template_kwargs.enable_thinking`. Honoured by Qwen3/llama.cpp; no-op on ds4.c. |
| `--reasoning-effort` | `low` | Top-level `reasoning_effort`. Valid: `low`, `medium`, `high`, `none` (omit field). See LLM section for ds4.c quirks. |
| `--asr-addr` | (stdin) | UDP bind for ASR input, e.g. `0.0.0.0:9876`. If unset, reads stdin. |
| `--tts-out` | (none) | UDP target for sentence streaming, e.g. `127.0.0.1:9877`. |
| `--tts-flush-url` | (none) | Legacy HTTP `/flush` URL. Dead code; `[FLUSH]` UDP sentinel is used instead. |
| `--echo-dedup-threshold` | `0.6` | Jaccard token overlap with recent (30s) assistant sentences. Inputs at or above are dropped. Inputs of ≤2 tokens always pass (so user can still say "stop"). `0.0` disables. |
| `--mcp` | (none, repeatable) | Spawn an MCP server subprocess; expose its tools. Value is a shell-tokenised command. |
| `--log-llm` | `false` | Dump `[llm-request]` and `[llm-response]` on stderr per turn. |

## Known limitations

- **Acoustic AEC in the same room is hardware-bound.** Mac speakers + Mac built-in mic gives 30 dB ERLE on a controlled short phrase but degrades to 0–10 dB during long agent monologues (suspected Mac driver compression breaking linearity). Use headphones for hands-free use, or move to a directional USB mic + external speaker.
- **TTS is CPU-only on Mac**, ~1.07× realtime. ≈1–2 s synthesis per sentence is fine for short sentences, painful for long ones — the system prompt explicitly steers against markdown / bullets / tables to keep sentences short.
- **DeepSeek V4 Flash emits visible chain-of-thought inline.** Even at `reasoning_effort: low` the user hears the reasoning before the answer. No client-side suppression is possible without a separate `reasoning_content` field, which ds4.c does not send.
- **WebRTC `voice_detected` and `gain` stats are unreliable.** The library only updates them on certain frame patterns; trust the per-frame `ERLE=` field computed in `transcribe_live`'s diagnostic line instead.
- **No VAD.** Random low-level mic hiss can be transcribed during silence.

## Troubleshooting

- `LLM HTTP 400: invalid JSON request` → the backend rejected an unknown field or value. Hit `GET /v1/models` and check `supported_parameters`. Common cause on ds4.c: `--reasoning-effort minimal` (use `low` or `none`).
- `LLM HTTP 400` with an otherwise-valid request → some backends reject `chat_template_kwargs` entirely. Currently harmless on ds4.c, but if you see this against a new backend, that field is the first suspect.
- **First sentence of a new turn is lost** → speak-server flush race. Confirm the agent is using the in-band `[FLUSH]` UDP sentinel (the default since commit `3a0c811`), not the legacy `--tts-flush-url` HTTP POST. The HTTP flush handler can drain UDP datagrams that arrived just behind it.
- **No audio out of speak-server right after rebuild** → macOS application firewall sees the new binary hash as a new app and prompts on first network use. Acknowledge the popup. If outbound UDP looks broken, this is usually the cause.
- **Real-time pacing feels marginal** → check whether the UDP paths are routing over Tailscale (`gx10-96b6`) instead of LAN (`192.168.0.192`). LAN only for the audio paths.
- **AEC ERLE is ~0 dB after restart** → calibration phrase may not have fired. Confirm `transcribe_live` was launched with `--calibrate-url http://192.168.0.175:9878/calibrate` and speak-server's HTTP listener is up before transcribe_live starts. Manual recovery: `curl -X POST http://127.0.0.1:9878/calibrate`.
- **ASR transcribes the assistant's own voice as user input** → AEC is leaking. Either tune `--webrtc-stream-delay-ms`, or rely on the agent's `--echo-dedup-threshold` (default 0.6) as a textual safety net.
- **`ds4-server` binary missing on box** → build from source per **Obtain model artifacts → LLM model + inference engine**: `git clone https://github.com/antirez/ds4.git && cd ds4 && make && ./download_model.sh q2`. Workaround if the box is too small for the Q2 quant (≪128 GB RAM): point `--llm-url` at any OpenAI-compatible alternative (e.g. `llama-server` on the box) — the agent does not depend on this specific engine.
- **Kokoro model files missing** (`speak-server` errors loading `model.safetensors` or `voices/af_heart.safetensors`) → see **Obtain model artifacts → TTS models**. Recipe A (`cargo run --release --bin download-model`) is the primary path; Recipe B (`curl`) is the TLS fallback.
- **Nemotron model files missing** (`transcribe_live` errors loading `--st` / `--tok` paths) → run `bash tools/get_model.sh` from `~/rust/nemotron-speech`. Idempotent; safe to re-run.
- **`tools/get_model.sh` fails on torch/safetensors check** → install Python deps: `python3 -m pip install torch safetensors`.

## Not in scope

- **No Metal acceleration for TTS.** `speak-server` runs on CPU. Metal would speed synthesis 2–5×; deferred until needed.
- **No VAD / energy gate** on the box mic path.
- **No automatic backend discovery.** The agent does not probe `/v1/models` at startup; the operator picks `--llm-url` and the backend's quirks are static knowledge.
- **No on-box TTS.** Moving `speak-server` to the box would unlock CUDA but introduces a network-audio-output problem.
- **No persistent conversation state across agent restarts.** History lives in process memory only.
