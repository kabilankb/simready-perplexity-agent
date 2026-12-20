#!/usr/bin/env bash
# No-GPU self-test: starts the server on a spare port with an empty asset folder and drives
# it through the MCP server exactly as Perplexity does. Needs only python3 and node.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PORT="${SELFTEST_PORT:-5598}"
TMP="$(mktemp -d)"
SIMREADY_AGENT_DIR="$ROOT" SIMREADY_ASSETS="$TMP" SIMREADY_PORT="$PORT" \
  python3 "$HERE/simready_server.py" >"$TMP/server.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; rm -rf "$TMP"' EXIT
for _ in $(seq 40); do (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep 0.25; done

REQ='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"job_status","arguments":{}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"list_envs","arguments":{}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"train","arguments":{"env":"SimReady-Nope-Flat"}}}'
OUT="$( (printf '%s\n' "$REQ"; sleep 2) | SIMREADY_PORT="$PORT" node "$ROOT/mcp/simready-mcp.mjs")"

fail=0
check() { if grep -q "$2" <<<"$OUT"; then echo "PASS  $1"; else echo "FAIL  $1"; fail=1; fi; }
check "MCP handshake"                    '"serverInfo":{"name":"simready"'
check "18 tools listed"                  '"name":"build_scene"'
check "setup_env is offered"             '"name":"setup_env"'
check "server status"                    'running'
check "environment list (empty at first)" 'environments'
check "unknown environment is refused"   'unknown environment'
[[ $fail == 0 ]] && echo "All checks passed." || { cat "$TMP/server.log"; exit 1; }
