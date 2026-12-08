# Provenance of demo/session_demo.jsonl

Recorded 2026-11-10 (PST evening) on a CPU-only run. Five Hermes Agent turns in one session
(`scripts/record_demo.sh 5`), traced by `sae_trace` v0.3.0 (the hook and matching code is unchanged since the recording, only the `/sae demo` message text and the dashboard changed after it).

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| Model file sha256 | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` (`model.safetensors`) |
| SAE | `HuggingAnalist/sae-qwen2.5-0.5B-res`, revision `59535fa7275112a34424fe247028d2b8391c63c9`, residual hook `model.layers.{16,18}`, `d_sae` 14336 |
| SAE file sha256 | layer 16 `972a8a6529ebbe766d63450455f450cb7fb05726f210e552224153dc91751d55`, layer 18 `56857ee294648459228166ebc746756fbda9a2743435699341e45890a643ddb1` |
| Server | `sae_serve.py` from SolshineCode/hermes-sae at commit `fb233bc6b1c8044d48ed64b807530973ab3b495d` (file sha256 prefix `5d44fad0e90b359c`), float32, greedy decoding (`temperature` 0), top-k 50 per token |
| Streaming | `scripts/stream_adapter.py` in front of the server (Hermes requires a streaming response) |
| Runtime | CPU only (`CUDA_VISIBLE_DEVICES=""`), Intel Xeon E5-2609 v2, 8 cores. torch 2.14.0+cpu, transformers 5.13.0, Python 3.14.4 |
| Agent | Hermes Agent v0.21.7+500 (`8f817911723e`), `-t file` toolset, scratch working directory with two small text files |
| Config | `model.provider custom`, `model.context_length 65536` (Hermes minimum, a config value only) |

## What the trace contains

Five turns, all finished with `stop`, none called a tool. The 0.5B model wrote its commands in
markdown code fences instead of making tool calls, so the session shows no tool-call turns.
All five turns matched their sidecar record by `content_match`.

The server also logged three records for Hermes's session-title calls. Those fire no `post_api_request` hook,
and the plugin correctly left them unclaimed. A first recording of this session, made before
the `content_match` tier existed, attached those title records to the wrong turns. It was
discarded and the session was re-recorded with the fixed plugin.

## What it does not show

It is a pipeline demonstration. Nothing here establishes that any feature detects any behavior.
