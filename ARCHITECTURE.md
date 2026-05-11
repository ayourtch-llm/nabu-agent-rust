# nabu-agent voice loop — architecture and setup

This document describes the full-duplex voice loop built around `nabu-agent-rust`. It is self-contained: a future user with three fresh clones (`kokoro-tts`, `nemotron-speech`, `nabu-agent-rust`) plus a working LLM backend can reconstruct the running system from this file alone.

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

Current backend: **DeepSeek V4 Flash** served by the **ds4.c** inference engine on `http://192.168.0.192:8000`.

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
sudo apt install meson libclang-dev libc6-dev linux-libc-dev build-essential
```

Mac (Homebrew, only if building `webrtc-aec` on Mac for dev/test):

```bash
brew install meson
```

`webrtc-audio-processing-sys` builds bundled C++ via meson — both Mac and box need meson when `--features webrtc-aec` is in play.

### Cargo commands

| Component | Where | Command |
|---|---|---|
| `transcribe_live` (production, box) | `~/rust/nemotron-speech` | `cargo build --release --features cuda,webrtc-aec --bin transcribe_live` |
| `transcribe_live` (Mac dev, no GPU) | `~/rust/nemotron-speech` | `cargo build --release --bin transcribe_live` |
| `aec_check` (offline AEC validator) | `~/rust/nemotron-speech` | `cargo build --release --features webrtc-aec --bin aec_check` |
| `udp_mic_send` | `~/rust/nemotron-speech` | `cargo build --release --bin udp_mic_send` |
| `speak-server` | `~/rust/kokoro-tts` | `cargo build --release --bin speak-server` |
| `nabu-agent-rust` | `~/rust/nabu-agent-rust` | `cargo build --release --bin nabu-agent-rust` |

## Launch order and incantations

Order: box LLM server (assumed pre-existing) → box `transcribe_live` → Mac `speak-server` → Mac `udp_mic_send` → Mac `nabu-agent-rust`. UDP listeners tolerate starting before their senders, so the order is loose, but the LLM must be reachable before the first user turn.

### 1. LLM server (box, pre-existing)

Assumed already running on `192.168.0.192:8000` (ds4.c serving `deepseek-v4-flash`). Not managed by this project.

### 2. `transcribe_live` (box, over SSH)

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

### 3. `speak-server` (Mac)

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

`--save-wav-dir` is optional but useful for after-the-fact AEC debugging. `--reference-out` is what closes the loop with `transcribe_live`'s `--reference-listen`.

### 4. `udp_mic_send` (Mac)

```bash
cd ~/rust/nemotron-speech
./target/release/udp_mic_send 192.168.0.192:9999
```

Streams the default cpal input device at 50 pkt/s of 320-sample f32-LE frames.

### 5. `nabu-agent-rust` (Mac) — current production command

```bash
cd ~/rust/nabu-agent-rust
./target/release/nabu-agent-rust \
  --llm-url http://192.168.0.192:8000 \
  --asr-addr 0.0.0.0:9876 \
  --tts-out 127.0.0.1:9877 \
  --log-llm \
  --system "Reply with one sentence per line. Do not use markdown formatting (no bullets, asterisks, headers, bold or italics). Optimize for text-to-speech: keep responses concise and conversational, avoiding tables and code blocks."
```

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
- **AEC ERLE is ~0 dB after restart** → calibration phrase may not have fired. Confirm `transcribe_live` was launched with `--calibrate-url http://192.168.0.175:9878/calibrate` and speak-server's HTTP listener is up before transcribe_live starts.
- **ASR transcribes the assistant's own voice as user input** → AEC is leaking. Either tune `--webrtc-stream-delay-ms`, or rely on the agent's `--echo-dedup-threshold` (default 0.6) as a textual safety net.

## Not in scope

- **No Metal acceleration for TTS.** `speak-server` runs on CPU. Metal would speed synthesis 2–5×; deferred until needed.
- **No VAD / energy gate** on the box mic path.
- **No automatic backend discovery.** The agent does not probe `/v1/models` at startup; the operator picks `--llm-url` and the backend's quirks are static knowledge.
- **No on-box TTS.** Moving `speak-server` to the box would unlock CUDA but introduces a network-audio-output problem.
- **No persistent conversation state across agent restarts.** History lives in process memory only.
