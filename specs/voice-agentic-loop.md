# voice-agentic-loop — design + build instructions

You are picking up a self-contained build task. Read this whole doc, then
start. The user (Andrew) prefers exploratory framing for design questions
and commits at every validated milestone. He'll be around interactively;
prefer interactive testing once you have something runnable.

## What this is

A small Rust crate that bridges a streaming ASR (already built, see below)
to a streaming LLM (any OpenAI-compatible backend) with conversational
interrupts and stdio MCP tool calling. Voice in → LLM in/out → voice or
text out, with the user able to interrupt the model mid-reply.

This replaces a previous experiment, `llama-asr-chat`, that hacked
llama.cpp's KV cache to "splice" late-arriving user words into the
in-flight conversation. That worked but coupled us to one inference
backend. The agent loop is the right architecture: model-agnostic, tool
calling for free, cancellation is just an HTTP abort.

## Context — what's already built

Repo: `/Users/ayourtch/rust/nemotron-speech/` on Andrew's M1 Mac
(branch `main`, also pushed to `git@github.com:ayourtch-llm/nemotron-speech.git`).
This is a Rust + candle port of NVIDIA's nemotron-speech-streaming-en-0.6b
ASR. The README, `state.md`, and `~/.claude/projects/-Users-ayourtch-rust-nemotron-speech/memory/`
have the project context. **Read state.md before doing anything else.**

Relevant pieces of nemotron-speech for this task:

- `src/bin/transcribe_live.rs` is a binary that consumes audio (file, mic,
  or UDP) and emits transcribed text. It has these flags:
  - `--text-out <host:port>` — mirror each emitted chunk as a UDP datagram
    of plain text + `\n`.
  - `--coalesce-text` — buffer chunks within an utterance and emit one
    UDP datagram per utterance (when the idle-flush fires or the stream
    ends).
  - `--idle-flush-ms <N>` — utterance-boundary idle threshold in ms.
    Default 1500 (a comfortable natural-speech pause).
  - `--udp-listen <addr>` — accept raw f32-LE 16 kHz mono PCM audio.
- `src/bin/udp_mic_send.rs` (with `--features mic`) captures Mac mic and
  sends audio packets to a target.

Wire format the agent will consume:

> One UDP datagram per user utterance. Payload = plain text (UTF-8) + a
> trailing `\n`. No header. Coalesce-text mode is on whenever this agent
> is the consumer.

There is also an `examples/asr-chat/asr-chat.cpp` in the user's local
llama.cpp clone (in `~/rust/nemotron-speech/tmp/llama.cpp/`) that's the
PoC of the in-process KV-splice approach. It's instructive to read but
**don't try to extend it** — it's the wrong architecture for this task.

## Architecture

```
        ┌──────────────────┐
        │  nemotron-speech │       (already built; runs on the box or local)
        │  transcribe_live │
        │  --coalesce-text │
        └─────────┬────────┘
                  │  UDP, one datagram = one utterance, plain text + \n
                  ▼
        ┌──────────────────┐
        │   voice-agent    │       (this crate — what you're building)
        │                  │
        │   ASR receiver   │
        │   conversation   │
        │   LLM client     │       OpenAI-compatible /v1/chat/completions
        │   MCP client(s)  │       stdio JSON-RPC
        │                  │
        └─────┬───────┬────┘
              │       │
              │       └──► stdout (text response)
              │              and/or future TTS UDP
              ▼
        ┌──────────────────┐
        │  llama-server    │       (or vLLM, ollama, OpenAI, …)
        │  (Qwen3 ≥ 4B)    │
        └──────────────────┘
```

## Interrupt semantics — keep it simple

When a new ASR utterance arrives while the LLM is streaming a reply:

1. **Abort** the in-flight HTTP request (drop the response stream future).
2. Append the assistant's *partial* reply (whatever was streamed so far)
   to the conversation as a complete `assistant` message. This is
   important — without it, the model would have no record of what it
   just said.
3. Append the new utterance as a `user` message.
4. Start a new request. Stream the response.

That's it. No KV-cache surgery, no rewrite-history semantics. The
previous PoC's "soft splice" was clever but in practice nobody
actually wants it: when a person interrupts, they expect the model to
*react* to the interruption, not pretend they always said the longer
thing.

## Conversation state

Use the OpenAI chat-completions message format directly:

```rust
struct Message {
    role: String,           // "system" | "user" | "assistant" | "tool"
    content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
    tool_call_id: Option<String>,
}
```

Maintain `Vec<Message>` in the agent. Optional system prompt at startup
via a `--system <text>` flag.

For long sessions, eventual context-trim logic (drop oldest non-system
messages when token estimate exceeds some budget). Out of scope for v1
— let it grow until it 4xx's, then suggest a manual `/clear`-style
reset (or implement simple ring-buffer trimming if it's quick).

## Streaming HTTP

Use `reqwest` + manual SSE parsing, or `eventsource-client`, or
`async-openai` (which has streaming built in but is heavier).
**Recommended for this task:** plain `reqwest` with manual SSE
line-parsing. Each chunk is `data: {...json...}\n\n` with a sentinel
`data: [DONE]`.

Each delta has `choices[0].delta.content` (text fragment) or
`choices[0].delta.tool_calls[]` (tool calls accumulating across deltas
— note the index/id pattern is fiddly; consult OpenAI docs).

Print delta content to stdout immediately as it arrives. That's the
demo's main visible output for now; future work hooks TTS in here.

## Cancellation

Hold the streaming request inside a `tokio::select!` against:

- the SSE event stream
- the ASR receiver

When ASR fires during streaming: drop the response future, the
underlying TCP connection closes, llama-server stops generating within
~50 ms.

## Tool calling via MCP

MCP is a JSON-RPC protocol over stdio. The agent spawns one or more
MCP servers as subprocesses (configured via flags or a config file)
and exposes their tools to the LLM as `function` definitions in the
`/v1/chat/completions` request.

Loop:
1. Send request with available tools.
2. Stream response. If a `tool_call` arrives, accumulate args.
3. On stream end with `finish_reason == "tool_calls"`, invoke the
   relevant MCP server's tool method.
4. Append the assistant message (with tool_calls) and the tool result
   message to history.
5. Send a follow-up request without changing user state. Stream that
   response.

Existing Rust MCP crates (check current state on crates.io):
- `mcp-rs` / `rmcp` — relatively new, evolving fast.
- Vendoring a small wrapper is also fine; the protocol is small.

For v1, **start without MCP** — just the streaming chat loop and the
interrupt semantics. Add tool calling once that's solid.

## Suggested crate layout

This should be a **new** crate, not a member of nemotron-speech (no
code overlap, just a wire-format dependency).

```
voice-agent/
├── Cargo.toml
├── README.md
└── src/
    ├── main.rs           # CLI parsing, runtime setup
    ├── asr.rs            # UdpAsrSource: bind + recv loop, emit utterances
    ├── llm.rs            # OpenAI-compat client: stream + cancel
    ├── conv.rs           # Conversation state: messages, push, format
    ├── mcp.rs            # MCP client over stdio (later)
    └── bin/
        └── voice-agent.rs   # if you prefer a tools-based layout
```

Suggested location: `~/rust/voice-agent/` — sibling to nemotron-speech.
Andrew can move it later if he wants a workspace.

## Suggested dependencies

```toml
[dependencies]
tokio = { version = "1", features = ["rt-multi-thread", "macros", "sync", "net", "io-util", "time", "process"] }
reqwest = { version = "0.12", features = ["json", "stream"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
futures = "0.3"
clap = { version = "4", features = ["derive"] }
anyhow = "1"
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter"] }
bytes = "1"
```

For SSE parsing, you can hand-roll on top of `reqwest::Response::bytes_stream()`
— each event is a small line-oriented unit and the parsing is ~30 lines.

## Implementation steps

Each step is a commit. Keep `git log --oneline` readable.

### Step 1: scaffolding + plain stdin chat (no ASR yet)
- `cargo init` the crate.
- Implement `llm.rs`: function `stream_chat(messages, base_url, model, cancel_token)` that returns a stream of token deltas. Just text, no tool calls yet.
- Implement `conv.rs`: simple Vec<Message> + push helpers + reset.
- `main.rs`: CLI args (`--llm-url`, `--model`, `--system`). Read lines from stdin. For each line: push user message, stream response, print to stdout, push assistant message.

Testing: run `llama-server -m <gguf> -ngl 99` somewhere; point the
agent at it (`--llm-url http://192.168.0.192:8080`). Type, get
responses.

### Step 2: ASR input
- Implement `asr.rs`: bind UDP, recv_loop spawned task, emit utterances over a `mpsc::Receiver<String>`.
- `main.rs`: replace stdin with the ASR receiver.

Testing: run nemotron-speech with `--text-out <agent-host>:<port> --coalesce-text`. Speak. The agent should respond.

### Step 3: interrupt
- Wrap the streaming response in a `CancellationToken` (or just race
  the stream future against the ASR receiver in `select!`).
- On a new utterance during streaming: cancel, push partial assistant
  reply, push new user message, restart stream.
- Print a clear marker like `[interrupted]` to stdout when this
  happens, for debugging.

Testing: speak a long prompt, interrupt mid-reply, confirm the model
responds to the interruption with the previous partial response in
context.

### Step 4: MCP tool calling (separate, larger commit)
- Implement `mcp.rs`: stdio JSON-RPC client. Tool discovery on startup.
- Wire tools into the LLM request as the `tools` field.
- Handle `finish_reason: "tool_calls"` in the stream. Invoke MCP tools.
  Append result. Continue.
- Add a CLI flag `--mcp <command>` (repeatable) to spawn MCP servers.

Testing: pick a simple stdio MCP server (e.g., a filesystem tool, or a
shell-out to `date`/`echo`). Ask the LLM something that requires the
tool. Confirm it calls the tool and incorporates the result.

### Step 5 (stretch): TTS output
- Add `--tts-out <host:port>` flag. Forward streamed assistant text to
  that UDP target.
- Some external TTS process can consume it. Out of scope to implement
  the TTS itself.

## Tests / validations

For each step, validate before moving on:

- Step 1: chat works. Multi-turn context preserved.
- Step 2: ASR utterances drive the chat. End-to-end latency feels OK.
- Step 3: interrupt mid-reply produces a coherent transition. The
  partial response IS in the conversation history.
- Step 4: tool call → tool result → continued response. Multi-tool
  sequences work.

## Model floor

Use a **4B-class instruct model or larger** for this agent. Smaller
models (validated against Qwen3.5-0.8B-Q6) are mechanically compatible
— streaming, tool calls, abort-and-restart all work — but they fail
behaviorally on the interrupt-and-redirect path: when the user
interrupts mid-reply with "stop, count to 5", a small model tends to
ignore the directive and resume / restart the previous topic, because
the partial assistant text in history dominates its instruction
following. Validated against Qwen3.5-4B-Q6: clean cut, obeys redirect.

Tool calling exhibits the same effect: a small model can emit a
correctly-shaped `tool_calls` delta, but is more likely to
mis-prompt-engineer the call (wrong tool name, fabricated arguments)
under conversational pressure.

Treat 4B as the floor; bigger is better. Don't read "any
OpenAI-compatible backend" as "any model" — it's an API contract, not
a behavior guarantee.

## How to run llama-server (for testing)

On the CUDA box (`192.168.0.192`, `ssh ayourtch@192.168.0.192`):

```sh
cd ~/rust/nemotron-speech/tmp/llama.cpp
./build/bin/llama-server -m ../Qwen3.5-4B-UD-Q6_K_XL.gguf -ngl 99 -c 32768 --host 0.0.0.0 --port 8080
```

That exposes `/v1/chat/completions`. The agent points at
`http://192.168.0.192:8080`.

(If you need to (re)build llama-server: `cmake --build build -j --target llama-server` from the same dir. cuda is already configured.)

## Future: textual echo dedup (small, easy, post-v1)

When the speaker+mic hardware AEC is in place but occasionally lets
echo through, add a textual dedup at the agent layer. It's tiny: keep
the assistant message text the conversation state already holds; on
each incoming ASR utterance, fuzzy-match (token-set ratio is enough)
against the last ~30 s of assistant output and drop above some
threshold. Toggleable via `--echo-dedup` (default on once it lands).
Don't build it in v1 — but don't actively design against it; the
predicate hook can sit at the top of the ASR receive handler.

## Tradeoffs to flag back to Andrew

After step 3 is working, brief Andrew on:

- Cancellation latency on the LLM side (how fast does abort actually
  free up the GPU and start the next request?).
- Whether interrupted-assistant text in history confuses the model
  (e.g., dangling sentence). Possibly add a `[interrupted]` marker in
  the stored content.
- For very long contexts: ring-buffer trimming policy.

## Things to NOT do

- Don't extend `examples/asr-chat/asr-chat.cpp` — wrong architecture.
- Don't hard-code llama-server-specific behavior. The OpenAI API surface
  is the contract.
- Don't try to be clever with KV cache surgery. The HTTP-cancel +
  history-rewind approach IS the right thing.
- Don't write extensive comments or docs unless asked. Andrew prefers
  concise code; he'll ask for docs when he wants them.

## Workflow notes

Andrew has a tttt harness with multiple ptys:
- pty-2 / pty-5: SSH'd into the CUDA box.
- pty-3: local Mac shell with ssh-add'd identity (for `git push`).
- pty-6: HTTP server in the llama.cpp dir (you can `curl` source files
  from `http://192.168.0.192:8000/<path>` if needed).

Workflow: edit locally → commit → `git push` from pty-3 → `git pull`
from pty-2/5 → build/run on box. The CUDA box is `gx10-96b6` /
`192.168.0.192`. Andrew's Mac LAN IP is `192.168.0.175`.

Use the LAN address (`192.168.0.192`), not the Tailscale `100.x.x.x`,
for any latency-sensitive path.

Have fun. — previous-me 👋
