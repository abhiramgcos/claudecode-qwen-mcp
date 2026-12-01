#!/usr/bin/env bash
# Install the jetson-qwen MCP server for Claude Code on Linux (or macOS).
#
#   ./install.sh
#
# Optional environment variables:
#   INSTALL_DIR           where to install (default ~/.local/share/jetson-qwen-mcp)
#   JETSON_SSH            ssh target (user@host) to fetch the API key from; if unset,
#                         you are asked to paste the key
#   JETSON_QWEN_URL       server URL (default http://kuka-jetson.local:8080), e.g.
#                         http://<jetson-ip>:8080 if the .local name doesn't resolve
#   JETSON_QWEN_KEY_FILE  where to keep the API key (default ~/.config/jetson-qwen/api-key)
#   NO_REGISTER=1         install only; don't run `claude mcp add`
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${INSTALL_DIR:-$HOME/.local/share/jetson-qwen-mcp}"
JETSON="${JETSON_SSH:-}"
KEY_FILE="${JETSON_QWEN_KEY_FILE:-$HOME/.config/jetson-qwen/api-key}"
URL="${JETSON_QWEN_URL:-}"
CHECK_URL="${URL:-http://kuka-jetson.local:8080}"

command -v python3 >/dev/null || { echo "python3 is required"; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10+ is required"; exit 1; }

echo "==> Installing to $DIR"
mkdir -p "$DIR"
if [ "$SRC" != "$DIR" ]; then cp "$SRC/server.py" "$SRC/requirements.txt" "$DIR/"; fi
python3 -m venv "$DIR/.venv" || { echo "venv failed. On Debian/Ubuntu: sudo apt install python3-venv"; exit 1; }
"$DIR/.venv/bin/pip" install -q --disable-pip-version-check -r "$DIR/requirements.txt"

echo "==> API key ($KEY_FILE)"
mkdir -p "$(dirname "$KEY_FILE")"
chmod 700 "$(dirname "$KEY_FILE")"
if [ -s "$KEY_FILE" ]; then
  echo "    already present"
elif [ -n "$JETSON" ] && ssh -o ConnectTimeout=10 -o BatchMode=yes "$JETSON" 'cat ~/.config/llama-agent/api-key' > "$KEY_FILE.tmp" 2>/dev/null \
     && [ -s "$KEY_FILE.tmp" ]; then
  tr -d '\r\n' < "$KEY_FILE.tmp" > "$KEY_FILE"; rm -f "$KEY_FILE.tmp"
  echo "    copied from $JETSON over ssh"
else
  rm -f "$KEY_FILE.tmp"
  if [ -t 0 ]; then
    read -rsp "    Paste the API key (on the Jetson: cat ~/.config/llama-agent/api-key): " k; echo
    printf '%s' "$k" > "$KEY_FILE"
  else
    echo "    Could not fetch the key over ssh. Put it in $KEY_FILE and re-run."; exit 1
  fi
fi
chmod 600 "$KEY_FILE"

echo "==> Checking $CHECK_URL"
if curl -s -m 10 "$CHECK_URL/health" | grep -q ok; then
  echo "    server is up"
else
  echo "    WARNING: can't reach $CHECK_URL/health."
  echo "    If kuka-jetson.local doesn't resolve here, install mDNS (sudo apt install avahi-daemon libnss-mdns)"
  echo "    or re-run with JETSON_QWEN_URL=http://<jetson-ip>:8080"
fi

ENV_ARGS=()
[ -n "$URL" ] && ENV_ARGS+=(-e "JETSON_QWEN_URL=$URL")
[ -n "${JETSON_QWEN_KEY_FILE:-}" ] && ENV_ARGS+=(-e "JETSON_QWEN_KEY_FILE=$KEY_FILE")
CMD=(claude mcp add --scope user jetson-qwen ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} -- "$DIR/.venv/bin/python" "$DIR/server.py")

if [ "${NO_REGISTER:-0}" = 1 ]; then
  echo "==> Skipping registration. To register later:"; printf '    '; printf '%q ' "${CMD[@]}"; echo
elif command -v claude >/dev/null; then
  echo "==> Registering with Claude Code (user scope)"
  claude mcp remove jetson-qwen -s user >/dev/null 2>&1 || true
  "${CMD[@]}"
else
  echo "==> 'claude' not found on PATH. After installing Claude Code, run:"; printf '    '; printf '%q ' "${CMD[@]}"; echo
fi
echo "Done. Start a new Claude Code session and ask it to run qwen_status."
