#!/bin/bash
# Launch complete stack: API + UI

set -e

echo "🚀 Launching Fraud Detection System..."
echo ""

# Start Redis
echo "1️⃣  Starting Redis..."
if ! docker ps | grep -q redis; then
    docker run -d --name fraud-redis -p 6379:6379 redis:7-alpine
    echo "✓ Redis started on port 6379"
else
    echo "✓ Redis already running"
fi

# Start API in background
echo ""
echo "2️⃣  Starting API Server..."
cd "$(dirname "$0")/.."

# Check if API is already running
if ! lsof -i:8000 > /dev/null 2>&1; then
    nohup uvicorn serving.api:app --host 0.0.0.0 --port 8000 > logs/api.log 2>&1 &
    API_PID=$!
    echo "✓ API started on http://localhost:8000 (PID: $API_PID)"
    echo "  - Swagger docs: http://localhost:8000/docs"
    echo "  - ReDoc: http://localhost:8000/redoc"
    sleep 3
else
    echo "✓ API already running on port 8000"
fi

# Start UI
echo ""
echo "3️⃣  Starting Web UI..."
sleep 2
streamlit run ui/streamlit_app.py --server.port 8501 --server.address localhost &
UI_PID=$!

echo ""
echo "============================================"
echo "✅ Fraud Detection System Launched!"
echo "============================================"
echo ""
echo "🌐 Access Points:"
echo "  - Web UI:      http://localhost:8501"
echo "  - API Swagger: http://localhost:8000/docs"
echo "  - API ReDoc:   http://localhost:8000/redoc"
echo "  - Health:      http://localhost:8000/health"
echo "  - Metrics:     http://localhost:8000/metrics"
echo ""
echo "📊 Redis:        localhost:6379"
echo ""
echo "To stop all services:"
echo "  - Press Ctrl+C"
echo "  - Or run: ./scripts/stop_all.sh"
echo ""
echo "============================================"

# Wait for UI
wait $UI_PID
