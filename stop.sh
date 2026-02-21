#!/usr/bin/env bash
# ============================================================
#  Astraea — Stop Script
#  Stops all services: API, Worker, Docker
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- Colors ----------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

PID_DIR="$SCRIPT_DIR/.pids"

# ---------- Helpers ----------
log_info()  { echo -e "${CYAN}[ASTRAEA]${NC} $1"; }
log_ok()    { echo -e "${GREEN}[  OK  ]${NC} $1"; }
log_warn()  { echo -e "${YELLOW}[ WARN ]${NC} $1"; }

stop_service() {
    local name=$1
    local pid_file="$PID_DIR/$name.pid"

    if [ ! -f "$pid_file" ]; then
        log_warn "$name: PID file not found"
        return 0
    fi

    local pid
    pid=$(cat "$pid_file")

    if kill -0 "$pid" 2>/dev/null; then
        log_info "Stopping $name (PID: $pid)..."
        kill "$pid" 2>/dev/null

        # Wait up to 10s for graceful shutdown
        local tries=0
        while kill -0 "$pid" 2>/dev/null && [ $tries -lt 10 ]; do
            sleep 1
            tries=$((tries + 1))
        done

        # Force kill if still running
        if kill -0 "$pid" 2>/dev/null; then
            log_warn "$name did not shut down gracefully, sending SIGKILL..."
            kill -9 "$pid" 2>/dev/null
            sleep 1
        fi

        log_ok "$name stopped"
    else
        log_warn "$name was already stopped (PID: $pid)"
    fi

    rm -f "$pid_file"
}

# ---------- Flags ----------
STOP_DOCKER=true
if [ "${1:-}" = "--keep-docker" ] || [ "${1:-}" = "-k" ]; then
    STOP_DOCKER=false
fi

echo ""
echo -e "${BOLD}${RED}"
echo "    Stopping Astraea..."
echo -e "${NC}"

# ==========================================================
#  1. Stop Celery Worker
# ==========================================================
stop_service "worker"

# Kill orphan workers
ORPHAN_WORKERS=$(pgrep -f "celery.*astraea" 2>/dev/null || true)
if [ -n "$ORPHAN_WORKERS" ]; then
    log_info "Killing orphan Celery workers..."
    echo "$ORPHAN_WORKERS" | xargs kill 2>/dev/null || true
    sleep 2
    REMAINING=$(pgrep -f "celery.*astraea" 2>/dev/null || true)
    if [ -n "$REMAINING" ]; then
        echo "$REMAINING" | xargs kill -9 2>/dev/null || true
    fi
    log_ok "Orphan workers killed"
fi

# ==========================================================
#  2. Stop API (uvicorn)
# ==========================================================
stop_service "api"

# Kill orphan uvicorn processes
ORPHAN_API=$(pgrep -f "uvicorn astraea" 2>/dev/null || true)
if [ -n "$ORPHAN_API" ]; then
    log_info "Killing orphan uvicorn processes..."
    echo "$ORPHAN_API" | xargs kill 2>/dev/null || true
    sleep 2
    REMAINING=$(pgrep -f "uvicorn astraea" 2>/dev/null || true)
    if [ -n "$REMAINING" ]; then
        echo "$REMAINING" | xargs kill -9 2>/dev/null || true
    fi
    log_ok "Orphan uvicorn processes killed"
fi

# ==========================================================
#  3. Stop Docker (Postgres, Redis, MinIO)
# ==========================================================
if [ "$STOP_DOCKER" = true ]; then
    log_info "Stopping Docker services..."
    docker-compose -f "$SCRIPT_DIR/docker-compose.yml" stop 2>&1 | while read -r line; do
        echo -e "  ${CYAN}docker>${NC} $line"
    done
    log_ok "Docker services stopped"
    echo ""
    echo -e "  ${YELLOW}Note:${NC} Docker volumes (data) have been preserved."
    echo -e "  To remove everything: ${BOLD}docker-compose down -v${NC}"
else
    log_info "Docker kept running (--keep-docker)"
fi

# ==========================================================
#  Cleanup
# ==========================================================
rm -rf "$PID_DIR"

# ==========================================================
#  Summary
# ==========================================================
echo ""
echo -e "${BOLD}${GREEN}========================================${NC}"
echo -e "${BOLD}${GREEN}  Astraea stopped successfully!${NC}"
echo -e "${BOLD}${GREEN}========================================${NC}"
echo ""
echo -e "  To start again: ${BOLD}./start.sh${NC}"
echo ""
