#!/usr/bin/env bash
# ============================================================
#  Astraea — Status Script
#  Shows the state of all services
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_DIR="$SCRIPT_DIR/.pids"

# ---------- Colors ----------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

# Read saved port or use default
if [ -f "$PID_DIR/api.port" ]; then
    API_PORT=$(cat "$PID_DIR/api.port")
else
    API_PORT="${ASTRAEA_PORT:-8000}"
fi

check_pid() {
    local name=$1
    local pid_file="$PID_DIR/$name.pid"
    if [ -f "$pid_file" ]; then
        local pid
        pid=$(cat "$pid_file")
        if kill -0 "$pid" 2>/dev/null; then
            echo -e "  ${GREEN}●${NC} ${BOLD}$name${NC} — running (PID: $pid)"
            return 0
        else
            echo -e "  ${RED}●${NC} ${BOLD}$name${NC} — stopped (stale PID: $pid)"
            return 1
        fi
    else
        echo -e "  ${RED}●${NC} ${BOLD}$name${NC} — stopped"
        return 1
    fi
}

check_port() {
    local port=$1 name=$2
    if nc -z localhost "$port" 2>/dev/null; then
        echo -e "  ${GREEN}●${NC} ${BOLD}$name${NC} — port $port open"
        return 0
    else
        echo -e "  ${RED}●${NC} ${BOLD}$name${NC} — port $port closed"
        return 1
    fi
}

echo ""
echo -e "${BOLD}${CYAN}  Astraea — Service Status${NC}"
echo -e "${CYAN}  ─────────────────────────────────${NC}"
echo ""

echo -e "  ${BOLD}Infrastructure (Docker):${NC}"
check_port 5432 "PostgreSQL"
check_port 6379 "Redis"
check_port 9000 "MinIO"

echo ""
echo -e "  ${BOLD}Application:${NC}"
check_pid "api"
check_pid "worker"

echo ""
echo -e "  ${BOLD}Health Check (port $API_PORT):${NC}"
HEALTH=$(curl -s --max-time 3 "http://localhost:${API_PORT}/healthz" 2>/dev/null)
if [ -n "$HEALTH" ]; then
    STATUS=$(echo "$HEALTH" | python3 -c "import sys,json; print(json.load(sys.stdin).get('status','?'))" 2>/dev/null || echo "?")
    UPTIME=$(echo "$HEALTH" | python3 -c "import sys,json; u=json.load(sys.stdin).get('uptime_seconds',0); m=int(u)//60; s=int(u)%60; print(f'{m}m {s}s')" 2>/dev/null || echo "?")
    if [ "$STATUS" = "ok" ]; then
        echo -e "  ${GREEN}●${NC} API status: ${GREEN}$STATUS${NC} (uptime: $UPTIME)"
    else
        echo -e "  ${YELLOW}●${NC} API status: $STATUS"
    fi
else
    echo -e "  ${RED}●${NC} API not responding"
fi

echo ""
