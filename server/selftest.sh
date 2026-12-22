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
NTOOLS="$(grep -o '"inputSchema"' <<<"$OUT" | wc -l)"
if [[ "$NTOOLS" == 19 ]]; then echo "PASS  19 tools listed"; else echo "FAIL  expected 19 tools, got $NTOOLS"; fail=1; fi
check "setup_env is offered"             '"name":"setup_env"'
check "server status"                    'running'
check "environment list (empty at first)" 'environments'
check "unknown environment is refused"   'unknown environment'

# The server must refuse what a web page, another host name or a stray client could send.
code() { curl -s -o /dev/null -w '%{http_code}' -m 5 "$@"; }
body() { curl -s -m 5 "$@"; }
B="http://127.0.0.1:$PORT"; J='Content-Type: application/json'
expect() { if [[ "$2" == "$3" ]]; then echo "PASS  $1"; else echo "FAIL  $1 (got $3, want $2)"; fail=1; fi; }
expect "request from a web page refused"      403 "$(code -H 'Origin: http://example.com' "$B/status")"
expect "request naming another host refused"  403 "$(code -H 'Host: example.com' "$B/status")"
expect "non-JSON POST refused"                415 "$(code -X POST -H 'Content-Type: text/plain' -d '{}' "$B/stop")"
expect "import from another site refused"     409 "$(code -X POST -H "$J" -d '{"url":"https://example.com/datasets/a/b/blob/main/x.usd"}' "$B/assets/import")"
expect "import of a local file refused"       409 "$(code -X POST -H "$J" -d '{"url":"file:///etc/passwd"}' "$B/assets/import")"
if ss -ltn 2>/dev/null | grep -q "0.0.0.0:$PORT"; then echo "FAIL  listening on all interfaces"; fail=1; else echo "PASS  listening on 127.0.0.1 only"; fi
# The importer must keep every downloaded file inside the asset folder.
if python3 "$HERE/test_import_paths.py"; then echo "PASS  downloads are confined to the asset folder"; else echo "FAIL  download confinement"; fail=1; fi
if python3 "$HERE/test_scene_words.py" >/dev/null; then echo "PASS  scene requests: counts, matching, working-height tables"; else echo "FAIL  scene request reading (run server/test_scene_words.py)"; fail=1; fi

[[ $fail == 0 ]] && echo "All checks passed." || { cat "$TMP/server.log"; exit 1; }
