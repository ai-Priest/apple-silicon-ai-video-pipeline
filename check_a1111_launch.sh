#!/bin/bash
# check_a1111_launch.sh — Milestone 3.1
# MVP3: Senja Music Visualizer
# Mac Studio M1 Max — Pre-flight check for A1111 launch readiness
#
# Run from Mac Studio Terminal BEFORE launching A1111:
#   chmod +x check_a1111_launch.sh
#   ./check_a1111_launch.sh
#
# Expected: all checks PASS, no zombie python processes found.
# ---------------------------------------------------------------

set -uo pipefail

PASS=0
FAIL=0

echo "============================================================"
echo "  MVP3 — A1111 Pre-Launch Check"
echo "  Mac Studio M1 Max | Apple Silicon MPS"
echo "============================================================"
echo ""

# ---------------------------------------------------------------
# Load .env if present
# ---------------------------------------------------------------
ENV_FILE="$(dirname "$0")/.env"
if [ -f "$ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
    echo "[ENV] Loaded: $ENV_FILE"
else
    echo "[ENV] WARNING — .env not found at $ENV_FILE"
    echo "       Set A1111_DIR manually or create .env first."
fi
echo ""

# ---------------------------------------------------------------
# 1. Hostname check — must be on Mac Studio, not Mac Mini
# ---------------------------------------------------------------
echo "[1] Hostname verification"
HOSTNAME=$(hostname)
COMPUTER_NAME=$(scutil --get ComputerName 2>/dev/null || echo "unknown")
LOCAL_HOST=$(scutil --get LocalHostName 2>/dev/null || echo "unknown")
echo "    hostname:      $HOSTNAME"
echo "    ComputerName:  $COMPUTER_NAME"
echo "    LocalHostName: $LOCAL_HOST"
COMBINED="$HOSTNAME $COMPUTER_NAME $LOCAL_HOST"
if echo "$COMBINED" | grep -qi "ai.priest\|ai_priest\|macstudio\|studio"; then
    echo "    PASS — confirmed on Mac Studio"
    PASS=$((PASS + 1))
else
    echo "    WARNING — cannot confirm this is Mac Studio"
    echo "             Expected: ai-Priest-Studio or similar in any of the above"
    echo "             If you are on Mac Mini, switch to Mac Studio first."
    FAIL=$((FAIL + 1))
fi
echo ""

# ---------------------------------------------------------------
# 2. Zombie python process check (pre-flight from MVP2)
# ---------------------------------------------------------------
echo "[2] Zombie python process check"
ZOMBIES=$(ps aux | grep python | grep -v grep | grep -v "check_a1111_launch" || true)
if [ -z "$ZOMBIES" ]; then
    echo "    PASS — no python processes running"
    PASS=$((PASS + 1))
else
    echo "    WARNING — python processes already running:"
    echo "$ZOMBIES" | while IFS= read -r line; do
        echo "             $line"
    done
    echo ""
    echo "    ACTION REQUIRED: Kill these before launching A1111:"
    echo "             kill -9 <PID>   (replace <PID> from above)"
    FAIL=$((FAIL + 1))
fi
echo ""

# ---------------------------------------------------------------
# 3. A1111 directory
# ---------------------------------------------------------------
echo "[3] A1111 directory"
A1111_DIR="${A1111_DIR:-$HOME/stable-diffusion-webui}"
if [ -d "$A1111_DIR" ]; then
    echo "    PASS — found: $A1111_DIR"
    PASS=$((PASS + 1))
else
    echo "    FAIL — not found: $A1111_DIR"
    echo "           Clone with:"
    echo "           git clone https://github.com/AUTOMATIC1111/stable-diffusion-webui $A1111_DIR"
    FAIL=$((FAIL + 1))
fi
echo ""

# ---------------------------------------------------------------
# 4. webui-user.sh exists and contains COMMANDLINE_ARGS
# ---------------------------------------------------------------
echo "[4] webui-user.sh COMMANDLINE_ARGS"
WEBUI_USER="$A1111_DIR/webui-user.sh"
if [ ! -f "$WEBUI_USER" ]; then
    echo "    FAIL — webui-user.sh not found at: $WEBUI_USER"
    echo "           Create it from the template:"
    echo "           cp $A1111_DIR/webui-user.sh.example $WEBUI_USER   (if exists)"
    echo "           Or create manually — see COMMANDLINE_ARGS below."
    FAIL=$((FAIL + 1))
else
    REQUIRED_FLAGS=(
        "--skip-torch-cuda-test"
        "--upcast-sampling"
        "--no-half-vae"
        "--use-cpu interrogate"
    )
    ALL_FLAGS_PRESENT=true
    for flag in "${REQUIRED_FLAGS[@]}"; do
        if grep -qF -- "$flag" "$WEBUI_USER"; then
            echo "    PASS — flag present: $flag"
            PASS=$((PASS + 1))
        else
            echo "    FAIL — flag MISSING: $flag"
            FAIL=$((FAIL + 1))
            ALL_FLAGS_PRESENT=false
        fi
    done

    if [ "$ALL_FLAGS_PRESENT" = false ]; then
        echo ""
        echo "    ACTION: Add the following line to webui-user.sh:"
        echo '    export COMMANDLINE_ARGS="--skip-torch-cuda-test --upcast-sampling --no-half-vae --use-cpu interrogate"'
    fi
fi
echo ""

# ---------------------------------------------------------------
# 5. webui.sh launch script exists
# ---------------------------------------------------------------
echo "[5] webui.sh exists"
WEBUI_SH="$A1111_DIR/webui.sh"
if [ -f "$WEBUI_SH" ]; then
    echo "    PASS — found: $WEBUI_SH"
    PASS=$((PASS + 1))
else
    echo "    FAIL — webui.sh not found"
    echo "           A1111 may not be cloned yet, or wrong directory."
    FAIL=$((FAIL + 1))
fi
echo ""

# ---------------------------------------------------------------
# 6. Port 7860 availability (default A1111 port)
# ---------------------------------------------------------------
echo "[6] Port 7860 availability"
if lsof -iTCP:7860 -sTCP:LISTEN &>/dev/null; then
    echo "    WARNING — something is already listening on port 7860"
    lsof -iTCP:7860 -sTCP:LISTEN | tail -n +2
    echo "             A1111 will fail to start. Kill the process above first."
    FAIL=$((FAIL + 1))
else
    echo "    PASS — port 7860 is free"
    PASS=$((PASS + 1))
fi
echo ""

# ---------------------------------------------------------------
# 7. Project working directory
# ---------------------------------------------------------------
echo "[7] Project working directory"
PROJECT_DIR="${PROJECT_DIR:-$HOME/AI_Dojo/Projects/MVP3_Senja_Visualizer}"
if [ -d "$PROJECT_DIR" ]; then
    echo "    PASS — found: $PROJECT_DIR"
    PASS=$((PASS + 1))
else
    echo "    FAIL — not found: $PROJECT_DIR"
    echo "           mkdir -p $PROJECT_DIR"
    FAIL=$((FAIL + 1))
fi
echo ""

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
TOTAL=$((PASS + FAIL))
echo "============================================================"
echo "  RESULT: $PASS/$TOTAL checks passed"
if [ "$FAIL" -eq 0 ]; then
    echo ""
    echo "  READY — safe to launch A1111:"
    echo "  cd $A1111_DIR && ./webui.sh"
else
    echo ""
    echo "  NOT READY — resolve $FAIL issue(s) above before launching."
fi
echo "============================================================"
