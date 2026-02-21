#!/usr/bin/env bash
# ============================================================
#  Astraea — Startup Script
#  Starts all services: Docker (Postgres, Redis, MinIO),
#  migrations, API (uvicorn) and Worker (Celery)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- Colors ----------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

# ---------- Config ----------
API_PORT="${ASTRAEA_PORT:-8000}"
API_HOST="${ASTRAEA_HOST:-0.0.0.0}"
LOG_DIR="$SCRIPT_DIR/logs"
PID_DIR="$SCRIPT_DIR/.pids"

# ---------- Helpers ----------
log_info()  { echo -e "${CYAN}[ASTRAEA]${NC} $1"; }
log_ok()    { echo -e "${GREEN}[  OK  ]${NC} $1"; }
log_warn()  { echo -e "${YELLOW}[ WARN ]${NC} $1"; }
log_err()   { echo -e "${RED}[ERROR ]${NC} $1"; }

check_command() {
    if ! command -v "$1" &>/dev/null; then
        log_err "$1 not found. Please install it before continuing."
        exit 1
    fi
}

wait_for_port() {
    local port=$1 name=$2 tries=0 max=30
    while ! nc -z localhost "$port" 2>/dev/null; do
        tries=$((tries + 1))
        if [ $tries -ge $max ]; then
            log_err "$name did not respond on port $port after ${max}s"
            return 1
        fi
        sleep 1
    done
    log_ok "$name ready on port $port"
}

save_pid() {
    echo "$2" > "$PID_DIR/$1.pid"
}

find_free_port() {
    local port=$1
    while nc -z localhost "$port" 2>/dev/null; do
        log_warn "Port $port is already in use, trying $((port + 1))..." >&2
        port=$((port + 1))
    done
    echo "$port"
}

# ---------- Pre-checks ----------
echo ""
echo -e "${BOLD}${CYAN}"
echo "     █████╗ ███████╗████████╗██████╗  █████╗ ███████╗ █████╗ "
echo "    ██╔══██╗██╔════╝╚══██╔══╝██╔══██╗██╔══██╗██╔════╝██╔══██╗"
echo "    ███████║███████╗   ██║   ██████╔╝███████║█████╗  ███████║"
echo "    ██╔══██║╚════██║   ██║   ██╔══██╗██╔══██║██╔══╝  ██╔══██║"
echo "    ██║  ██║███████║   ██║   ██║  ██║██║  ██║███████╗██║  ██║"
echo "    ╚═╝  ╚═╝╚══════╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝"
echo -e "${NC}"
echo -e "    ${BOLD}Multimodal AI Forensic System${NC}"
echo ""

check_command docker
check_command python3
check_command nc

mkdir -p "$LOG_DIR" "$PID_DIR"

# ---------- Check if already running ----------
if [ -f "$PID_DIR/api.pid" ]; then
    OLD_PID=$(cat "$PID_DIR/api.pid")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        log_warn "Astraea is already running (API PID: $OLD_PID)"
        log_warn "Run ./stop.sh first or use ./restart.sh"
        exit 1
    fi
fi

# ==========================================================
#  1. Docker: Postgres, Redis, MinIO
# ==========================================================
log_info "Starting Docker services (Postgres, Redis, MinIO)..."
docker-compose -f "$SCRIPT_DIR/docker-compose.yml" up -d postgres redis minio 2>&1 | while read -r line; do
    echo -e "  ${CYAN}docker>${NC} $line"
done

log_info "Waiting for services to be ready..."
wait_for_port 5432 "PostgreSQL"
wait_for_port 6379 "Redis"
wait_for_port 9000 "MinIO"

# ==========================================================
#  2. Database migrations
# ==========================================================
log_info "Running migrations (Alembic)..."
if python3 -m alembic upgrade head >> "$LOG_DIR/migration.log" 2>&1; then
    log_ok "Migrations applied successfully"
else
    log_warn "Migrations failed — check $LOG_DIR/migration.log"
fi

# ==========================================================
#  3. Resolve port conflicts
# ==========================================================
API_PORT=$(find_free_port "$API_PORT")

# ==========================================================
#  4. API (uvicorn)
# ==========================================================
log_info "Starting API on port $API_PORT..."
nohup python3 -m uvicorn astraea.main:app \
    --host "$API_HOST" \
    --port "$API_PORT" \
    >> "$LOG_DIR/api.log" 2>&1 &
API_PID=$!
save_pid "api" "$API_PID"

# Save the actual port for status/stop scripts
echo "$API_PORT" > "$PID_DIR/api.port"

sleep 2
if kill -0 "$API_PID" 2>/dev/null; then
    wait_for_port "$API_PORT" "API (uvicorn)"
else
    log_err "API failed to start — check $LOG_DIR/api.log"
    exit 1
fi

# ==========================================================
#  5. Celery Worker
# ==========================================================
log_info "Starting Celery Worker..."
nohup python3 -m celery \
    -A astraea.tasks.celery_app worker \
    --loglevel=info \
    --concurrency=2 \
    -Q analysis \
    >> "$LOG_DIR/worker.log" 2>&1 &
WORKER_PID=$!
save_pid "worker" "$WORKER_PID"

sleep 2
if kill -0 "$WORKER_PID" 2>/dev/null; then
    log_ok "Celery Worker started (PID: $WORKER_PID)"
else
    log_warn "Celery Worker failed — check $LOG_DIR/worker.log"
    log_warn "The system works without the worker, but analyses won't be processed"
fi

# ==========================================================
#  6. Final health check
# ==========================================================
sleep 1
echo ""
HEALTH=$(curl -s "http://localhost:$API_PORT/healthz" 2>/dev/null || echo '{"status":"unreachable"}')
if echo "$HEALTH" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['status']=='ok'" 2>/dev/null; then
    log_ok "Health check: OK"
else
    log_warn "Health check returned: $HEALTH"
fi

# ==========================================================
#  Summary
# ==========================================================
echo ""
echo -e "${BOLD}${GREEN}========================================${NC}"
echo -e "${BOLD}${GREEN}  Astraea started successfully!${NC}"
echo -e "${BOLD}${GREEN}========================================${NC}"
echo ""
echo -e "  ${BOLD}Frontend:${NC}    http://localhost:$API_PORT/"
echo -e "  ${BOLD}API Docs:${NC}    http://localhost:$API_PORT/docs"
echo -e "  ${BOLD}Health:${NC}      http://localhost:$API_PORT/healthz"
echo -e "  ${BOLD}MinIO:${NC}       http://localhost:9001/ (minioadmin/minioadmin)"
echo ""
echo -e "  ${BOLD}Logs:${NC}"
echo -e "    API:       $LOG_DIR/api.log"
echo -e "    Worker:    $LOG_DIR/worker.log"
echo -e "    Migration: $LOG_DIR/migration.log"
echo ""
echo -e "  ${BOLD}PIDs:${NC}"
echo -e "    API:       $API_PID (port $API_PORT)"
echo -e "    Worker:    $WORKER_PID"
echo ""
echo -e "  To stop: ${BOLD}./stop.sh${NC}"
echo ""
