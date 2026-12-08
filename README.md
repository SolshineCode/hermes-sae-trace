# sae_trace

Watch which sparse autoencoder (SAE) features fire inside a local model while Hermes Agent runs it.

`sae_trace` is a Hermes plugin. It pairs every agent turn with the SAE feature activations from the same forward pass that produced that turn's text, writes one trace line per turn, and ships a single-file dashboard that opens in any browser. Next to the transcript, you get the internal features that were active while the agent wrote it.

You don't need a GPU to try it. `/sae demo` replays a session recorded on a CPU with Qwen2.5-0.5B-Instruct and released SAEs.

![Summary tab of the sae_trace dashboard showing a five-turn demo session](assets/dashboard-summary.png)

## Try it in about a minute

```bash
hermes plugins install SolshineCode/hermes-sae-trace
hermes plugins enable sae_trace
hermes            # start a session, then type:
/sae demo
```

`/sae demo` copies a bundled recorded session into your Hermes home, prints a plain summary of it, and prints an address like `file:///.../dashboard.html#demo`. Open that in a browser. The recording is embedded in the page, so it works from `file://` with no server and no network. `#demo/timeline` and `#demo/explorer` open the other tabs, and **Load bundled demo** does the same from the page itself.

The demo is five real turns from Qwen2.5-0.5B-Instruct running under Hermes Agent v0.21.7 on a CPU, layers 16 and 18. That model is a weak agent. It wrote its commands in code fences instead of calling tools, so the session has no tool-call turns. Exact model and SAE revisions, file hashes and settings are in [`demo/PROVENANCE.md`](demo/PROVENANCE.md).

## What you see

| View | For | Shows |
| --- | --- | --- |
| Summary | Anyone running an agent | A sentence on what happened, turns traced, how many turns called tools, finish reasons, and which feature ids recur across turns |
| Timeline | Debugging a run | One box per agent turn, colored by kind (final answer, tool call, repetition flag). Click a box for that turn's text preview |
| Feature explorer | Interpretability work | Per-turn top features per layer with activation bars, and a session table of the strongest features |

`/sae summary` prints the Summary view in the terminal for your latest session.

## What it does and does not tell you

It records which feature ids were active and how strongly. What a feature means is a separate question the plugin can't answer.

My AAAI 2026 paper, Secret Agenda (https://arxiv.org/abs/2509.20393), found that SAE features auto-labeled for deception rarely fired during strategic lying in the models we tested. A label records what a feature was named for, and the feature can still miss that behavior. So the plugin attaches no labels. Recurring ids are listed as unverified pointers to inspect. The one behavior flag it can raise is repetition, from near-identical consecutive-token activations, and it is experimental because nobody has checked it against behavior yet. The bundled demo shows the pipeline running and nothing more. Don't read a feature id as a diagnosis.

## Run it live on your own model

The plugin reads a sidecar file written by an SAE-hooked, OpenAI-compatible server. The server wraps `model.generate()` with forward hooks and, in the same call that returns the completion, appends one JSON line of SAE features. One call means the features and the text come from the same forward pass and the same KV cache, with no second replay pass that could diverge.

Reference server: [SolshineCode/hermes-sae](https://github.com/SolshineCode/hermes-sae) (`sae_serve.py`). Any server that writes the sidecar schema below works.

1. Start the server on a model plus an SAE for it. A CPU is enough for a 0.5B model.
2. Hermes asks custom providers for a streamed response, and the reference server returns a single JSON body, which leaves Hermes with an empty stream and a retry loop. Put the adapter in front of it. It uses only the standard library and forwards to one URL.
   ```bash
   python3 scripts/stream_adapter.py --upstream http://127.0.0.1:8077 --port 8078
   ```
   A server that already streams can skip this step.
3. Point Hermes at it as a custom provider. Set `context_length` to at least 65536, which Hermes requires for any model. It is a config value and does not change the model.
   ```bash
   hermes config set model.provider custom
   hermes config set model.base_url http://127.0.0.1:8078/v1
   hermes config set model.default <served-model-id>
   hermes config set model.context_length 65536
   ```
4. Tell the plugin where the sidecar is, then restart Hermes.
   ```bash
   export HERMES_SAE_TRACE_FILE=/path/to/sae_history.jsonl
   ```
5. Run an agent session. Traces land in `$HERMES_HOME/sae_trace/<session_id>.jsonl`.
6. Use `/sae summary`, or open `dashboard.html` and load the trace. **Follow live** re-reads the file every 2 seconds in Chromium-based browsers.

`scripts/record_demo.sh` records a short five-turn session against a running server if you want to reproduce the bundled demo.

The tailer skips the sidecar's existing history at the first request of a run, so records the server wrote before that are never matched.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `HERMES_SAE_TRACE_FILE` | unset | Sidecar JSONL path. Without it the hooks do nothing |
| `HERMES_SAE_TRACE_OUT_DIR` | `$HERMES_HOME/sae_trace` | Where per-session traces and the demo copy go |
| `HERMES_SAE_TRACE_SKEW` | `10` | Time-window slack in seconds |
| `HERMES_SAE_TRACE_DEBUG` | off | Verbose plugin logging |

## Sidecar schema

One JSON object per line, appended in the same inference that produced the completion.

| Field | Required | Meaning |
| --- | --- | --- |
| `request_id` | recommended | Server-side request id. If it equals Hermes' `api_request_id`, matching is exact |
| `session_id` | optional | Hermes session id, if your server records one |
| `ts` or `timestamp` | yes for time-window matching | ISO-8601 or epoch seconds. A `Z` suffix is read as UTC, naive values as local time |
| `model` | recommended | Served model id, compared with the request's model for time-window matches |
| `feats_topk` | this or `npz_path` | `{layer: [[token_pos, feature_id, activation], ...]}` |
| `npz_path` | this or `feats_topk` | Path to raw activations, carried through as a pointer |
| `geometry` | optional | Per-record scalars such as `loop_frac_cos_gt_0.9`, used only for the experimental repetition flag |
| `layers`, `d_model`, `prompt_len`, `gen_len`, `same_inference` | optional | Provenance scalars, carried through |
| `gen_text` or `gen_text_preview` | optional | Truncated to 200 characters in the output |
| `allf` | optional | Full-dictionary activations. Never copied, flagged as `has_all_features` |

Unknown fields are ignored and malformed lines are skipped.

## Output

One line per correlated agent turn in `<out dir>/<session_id>.jsonl`:

```json
{
  "ts": "2026-11-10T17:12:31.902+00:00",
  "session_id": "20261110_171200_ab12cd",
  "turn_id": "turn-3",
  "api_request_id": "req-42",
  "model": "qwen25-0.5b-sae",
  "api_duration": 12.4,
  "match_confidence": "time_window",
  "finish_reason": "stop",
  "tool_calls": 0,
  "records": [
    {
      "request_id": "chatcmpl-...",
      "gen_len": 41,
      "top_features": {"16": [[40913, 8.31, 22]]},
      "gen_text_preview": "17 times 3 is 51."
    }
  ]
}
```

`top_features` is `{layer: [[feature_id, max_activation, n_tokens], ...]}`, the top 10 per layer by max activation. Turns with no matching sidecar record write nothing and are counted in `/sae status`.

## How turns are matched to records

`match_confidence` names the strongest evidence used.

| Tier | Evidence | Reliability |
| --- | --- | --- |
| `request_id` | Sidecar `request_id` equals Hermes' `api_request_id` | Exact. Needs the server to be given that id, which Hermes does not send by default |
| `session_id` | Sidecar `session_id` equals the Hermes session id | Strong, but Hermes 0.21.7 does not send its session id to providers, so this tier needs a server that learns it another way |
| `content_match` | The record falls in the request window and its logged `gen_text` equals the response text Hermes received | Strong. Works with any server that logs `gen_text` and returns it unchanged |
| `time_window` | The record falls in the request window and the model id is compatible | Heuristic. Fine for one session on one server, and it can mis-attribute when calls overlap |

With the reference server, a single session matches by `content_match` whenever the model answers in text. A turn that returns only tool calls has no text to compare and falls back to `time_window`.

Hermes also calls the server for auxiliary work such as generating a session title. Those calls write sidecar records and fire no `post_api_request` hook, and they run while the next turn is in flight, so a time window can attach them to the wrong turn. That happened in my first recording, and it is why the `content_match` tier exists. When a record matches on content, the plugin leaves the other records in the window unclaimed.

## Disclosures

- **Files read:** the one sidecar path you set in `HERMES_SAE_TRACE_FILE`.
- **Files written:** per-session trace files under `HERMES_SAE_TRACE_OUT_DIR` (default `$HERMES_HOME/sae_trace`), and `demo_session.jsonl` when you run `/sae demo`. Trace lines contain a generated-text preview of up to 200 characters, so treat that directory like session logs.
- **Network:** none. The plugin makes no network requests and sends nothing anywhere.
- **Subprocesses, background processes, credentials, telemetry:** none.
- **Hooks:** `pre_api_request` and `post_api_request`, read-only. The plugin never modifies a request or response. Hook callbacks fail open, so a plugin error cannot break an agent turn.
- **Dependencies:** Python standard library only.

## Tests

```bash
pip install pytest pyyaml
python -m pytest tests
```

The suite covers the manifest, the runtime gate, sidecar tailing (offsets, partial lines, rotation), the matching tiers, the `/sae` command, the summary logic, and standalone loading.

## Disable

```bash
hermes plugins disable sae_trace
```

MIT license. Author: Caleb DeLeeuw ([SolshineCode](https://github.com/SolshineCode)).
