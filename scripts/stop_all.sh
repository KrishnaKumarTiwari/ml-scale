#!/bin/bash
# Stop all services

echo "🛑 Stopping Fraud Detection System..."

# Stop API
echo "Stopping API..."
pkill -f "uvicorn serving.api:app" || true

# Stop UI
echo "Stopping UI..."
pkill -f "streamlit run" || true

# Stop Redis
echo "Stopping Redis..."
docker stop fraud-redis 2>/dev/null || true
docker rm fraud-redis 2>/dev/null || true

echo ""
echo "✅ All services stopped!"
