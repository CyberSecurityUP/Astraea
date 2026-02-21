#!/usr/bin/env bash
# ============================================================
#  Astraea — Restart Script
#  Stops and restarts all services
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo -e "\033[1;33m  Restarting Astraea...\033[0m"
echo ""

"$SCRIPT_DIR/stop.sh" --keep-docker
echo ""
"$SCRIPT_DIR/start.sh"
