#!/usr/bin/env bash
# ==============================================================================
# NutriAI - Launch Script Running Both Services (FastAPI + React Frontend)
# ==============================================================================

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="python3"

echo "=========================================================="
echo "🥗 Starting NutriAI: Precision Nutrition Platform"
echo "=========================================================="
echo "⚙️  Service 1 [FastAPI Backend]:  http://127.0.0.1:8000"
echo "📚 Swagger Interactive Docs:      http://127.0.0.1:8000/docs"
echo "🎨 Service 2 [React Frontend]:   http://127.0.0.1:3000"
echo "=========================================================="

# Trap to cleanly shut down both background processes when stopped
cleanup() {
    echo ""
    echo "🛑 Stopping NutriAI services..."
    kill $BACKEND_PID $FRONTEND_PID 2>/dev/null
    wait $BACKEND_PID $FRONTEND_PID 2>/dev/null
    echo "✅ All services stopped."
    exit 0
}
trap cleanup SIGINT SIGTERM

# Start Service 1: FastAPI Backend Service (Port 8000)
cd "$PROJECT_DIR/backend"
"$PYTHON_BIN" main.py &
BACKEND_PID=$!

# Small pause to allow backend to bind port
sleep 1

# Start Service 2: React Frontend Service (Port 3000)
cd "$PROJECT_DIR/frontend"
"$PYTHON_BIN" -m http.server 3000 &
FRONTEND_PID=$!

echo ""
echo "🚀 Both services are running!"
echo "👉 Open React Frontend in your browser: http://127.0.0.1:3000"
echo "Press Ctrl+C to stop both services."

# Keep running
wait
