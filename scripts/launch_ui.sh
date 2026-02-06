#!/bin/bash
# Launch the Streamlit UI

set -e

echo "🚀 Launching Fraud Detection UI..."

# Navigate to project root
cd "$(dirname "$0")/.."

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "📦 Installing Streamlit..."
    pip install -r ui/requirements.txt
fi

# Launch Streamlit
echo "✨ Starting UI on http://localhost:8501"
streamlit run ui/streamlit_app.py --server.port 8501 --server.address localhost
