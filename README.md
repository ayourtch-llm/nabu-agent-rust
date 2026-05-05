# nabu-agent-rust

A small Rust agent that bridges a streaming ASR upstream to an
OpenAI-compatible LLM, with conversational interrupts and stdio MCP
tool calling.

```
ASR (UDP) ──► nabu-agent ──► /v1/chat/completions
                  │
                  └── stdio MCP tools (--mcp <command>)
```

Designed for the [`nemotron-speech`](https://github.com/ayourtch-llm/nemotron-speech)
ASR upstream: one UDP datagram per utterance, plain UTF-8 + `\n`. A
new utterance arriving mid-reply aborts the in-flight LLM stream,
preserves the partial assistant text in history, and starts the next
turn with the new utterance.

See [`specs/voice-agentic-loop.md`](specs/voice-agentic-loop.md) for
the full design.

## Run

```sh
# Stdin chat — useful for development.
cargo run -- --llm-url http://192.168.0.192:8080

# Voice-driven, listening for ASR datagrams on UDP.
cargo run -- --llm-url http://192.168.0.192:8080 --asr-addr 0.0.0.0:9876

# With one or more MCP tool servers.
cargo run -- \
    --llm-url http://192.168.0.192:8080 \
    --asr-addr 0.0.0.0:9876 \
    --mcp 'npx -y @modelcontextprotocol/server-everything'
```

Common flags: `--system <prompt>`, `--model <name>`,
`--max-tokens <N>`, `--temperature <T>`, `--enable-thinking` (off by
default; reasoning preamble is incompatible with voice latency).

## Model floor: 4B

Use a **4B-class instruct model or larger.** Smaller models are
mechanically compatible — streaming, tool calls, abort-and-restart all
work — but fail behaviorally on the interrupt-and-redirect path. When
the user interrupts mid-reply with e.g. "stop, count to 5 instead", a
small model tends to ignore the directive and resume the previous
topic, because the partial assistant text in history dominates its
instruction following. Validated against Qwen3.5-4B-Q6: clean cut,
obeys redirect. "Any OpenAI-compatible backend" is an API contract,
not a behavior guarantee.
