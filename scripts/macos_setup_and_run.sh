#!/usr/bin/env bash
# macOS (Apple Silicon M-series) setup & autonomous sniper launcher for pred_market_analyzer
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== 1. Checking uv package manager ==="
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== 2. Syncing Python 3.12 virtualenv & dependencies ==="
uv sync --group dev

echo "=== 3. Checking .env & Kalshi RSA private key ==="
mkdir -p "$HOME/.kalshi"
chmod 700 "$HOME/.kalshi"

if [[ ! -f "$REPO_DIR/.env" ]]; then
  cat <<'EOF' > "$REPO_DIR/.env"
KALSHI_API_KEY_ID=your_kalshi_key_id_here
KALSHI_PRIVATE_KEY_PATH=~/.kalshi/kalshi_key.pem
KALSHI_BASE_URL=https://api.elections.kalshi.com/trade-api/v2
EOF
  chmod 600 "$REPO_DIR/.env"
  echo "Created template .env -> Fill in KALSHI_API_KEY_ID and save your key to ~/.kalshi/kalshi_key.pem"
fi

echo "=== 4. Running test suite ==="
uv run pytest -q

cat <<'EOF'

Setup complete on macOS!

To run in DRY-RUN (paper) daemon mode first:
  set -a && source .env && set +a
  caffeinate -i uv run pred-market-sniper live-daemon --execution-style hybrid --cycle-seconds 180

To run LIVE autonomous 24/7 trading on your MacBook Air M5 (preventing idle sleep while plugged in):
  set -a && source .env && set +a
  caffeinate -i uv run pred-market-sniper live-daemon \
    --execution-style hybrid \
    --cycle-seconds 180 \
    --max-lots 8 \
    --max-notional-per-event 20.0 \
    --daily-max-loss 50.0 \
    --min-net-edge 0.12 \
    --polls 1 \
    --live \
    --confirm-live-trading='I_UNDERSTAND_REAL_MONEY_AT_RISK'
EOF
