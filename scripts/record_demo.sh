#!/usr/bin/env bash
# Record a short multi-turn Hermes session against a running SAE-hooked server,
# so the sae_trace plugin writes a per-turn trace you can open in dashboard.html.
#
# Prerequisites (see README "Run it live"):
#   - an SAE-hooked OpenAI-compatible server listening on SERVER_URL
#   - HERMES_HOME configured with model.provider=custom pointing at it
#   - sae_trace installed and enabled in that HERMES_HOME
#
# Usage: scripts/record_demo.sh [n_turns]   (default 5, max 5)
set -euo pipefail

N="${1:-5}"
: "${HERMES_HOME:?set HERMES_HOME to the Hermes home that has sae_trace enabled}"
: "${HERMES_SAE_TRACE_FILE:?set HERMES_SAE_TRACE_FILE to the server sidecar JSONL}"
export HERMES_SAE_TRACE_OUT_DIR="${HERMES_SAE_TRACE_OUT_DIR:-$HERMES_HOME/sae_trace}"
WORK="${SAE_DEMO_WORKDIR:-$(mktemp -d)}"
TURN_TIMEOUT="${SAE_DEMO_TURN_TIMEOUT:-900}"

mkdir -p "$WORK"
printf 'Project notes\n- ship the plugin\n- record the demo\n- write the README\n' > "$WORK/notes.txt"
printf 'Groceries: oats, tea, lentils\n' > "$WORK/groceries.txt"

PROMPTS=(
  "List the files in the current directory."
  "Read notes.txt and tell me what it says in one sentence."
  "What is 17 times 3?"
  "Which of the files you saw is longer, notes.txt or groceries.txt?"
  "Thanks. Summarize what you did in this session in one sentence."
)

SESSION=""
for ((i = 0; i < N && i < ${#PROMPTS[@]}; i++)); do
  echo "== turn $((i + 1)): ${PROMPTS[$i]}"
  if [ -z "$SESSION" ]; then
    out=$(timeout "$TURN_TIMEOUT" hermes chat -Q -t file --in "$WORK" -q "${PROMPTS[$i]}" 2>&1) || true
    SESSION=$(printf '%s\n' "$out" | sed -n 's/.*[Ss]ession[_ ]\?[Ii][Dd]:[[:space:]]*\([A-Za-z0-9_-]\+\).*/\1/p' | tail -1)
    echo "$out" | tail -5
    echo "== session id: ${SESSION:-<not found>}"
    [ -n "$SESSION" ] || { echo "could not read the session id; stopping"; exit 1; }
  else
    timeout "$TURN_TIMEOUT" hermes chat -Q -t file --in "$WORK" --resume "$SESSION" -q "${PROMPTS[$i]}" 2>&1 | tail -5 || true
  fi
done
echo "== done. traces in: $HERMES_SAE_TRACE_OUT_DIR"
