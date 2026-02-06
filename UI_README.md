# 🎨 Fraud Detection UI & API Documentation

Beautiful web interface and comprehensive API docs for the fraud detection system.

## 🚀 Quick Start

### Option 1: Launch Everything (Recommended)

```bash
./scripts/launch_all.sh
```

This starts:
- ✅ Redis cache (port 6379)
- ✅ FastAPI server (port 8000)
- ✅ Streamlit UI (port 8501)

**Access:**
- **Web UI**: http://localhost:8501
- **Swagger API**: http://localhost:8000/docs
- **ReDoc API**: http://localhost:8000/redoc

### Option 2: Launch UI Only

```bash
./scripts/launch_ui.sh
```

### Option 3: Manual Launch

```bash
# 1. Start Redis
docker run -d -p 6379:6379 redis:7-alpine

# 2. Start API
uvicorn serving.api:app --port 8000

# 3. Start UI (in new terminal)
streamlit run ui/streamlit_app.py
```

## 🎨 Web UI Features

### 🏠 Home Page
- System overview and key metrics
- Feature highlights
- Performance statistics
- Quick navigation

### 🔍 Live Detection
- **Interactive fraud checker**
- Real-time predictions
- Fraud risk gauge
- Detailed risk assessment
- Input form with all parameters:
  - Device information
  - Transaction details
  - Behavioral signals
- Visual feedback with charts

### 📊 Analytics Dashboard
- Transaction volume over time
- Fraud rate trends
- Fraud type distribution
- Response time histograms
- Key performance metrics

### ⚙️ System Information
- Model architecture details
- Feature schema breakdown
- Performance benchmarks
- System capabilities

### 📚 API Documentation
- Endpoint reference
- cURL examples
- Python SDK examples
- Links to interactive docs

## 📖 API Documentation

### Swagger UI
**URL**: http://localhost:8000/docs

Features:
- **Interactive API testing**
- Try all endpoints directly
- Request/response examples
- Schema definitions
- Authentication (if enabled)

### ReDoc
**URL**: http://localhost:8000/redoc

Features:
- **Beautiful documentation**
- Three-column layout
- Request/response samples
- Code examples
- Downloadable OpenAPI spec

### OpenAPI Specification
**URL**: http://localhost:8000/openapi.json

Download the complete OpenAPI spec for:
- Code generation
- Testing tools
- API clients

## 🔌 API Endpoints

### POST /predict
**Single transaction fraud detection**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "device_id": "iPhone_12_ABC",
    "ip_address": "203.0.113.45",
    "publisher_id": "news_pub",
    "country": "US"
  }'
```

Response:
```json
{
  "is_fraud": false,
  "fraud_score": 0.1234,
  "confidence": 0.8766,
  "reason": "ml_model",
  "latency_ms": 2.45,
  "used_ml_model": true
}
```

### POST /predict_batch
**Batch fraud detection**

```bash
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "requests": [
      {"device_id": "device_1", "ip_address": "1.2.3.4"},
      {"device_id": "device_2", "ip_address": "5.6.7.8"}
    ]
  }'
```

### GET /health
**Health check**

```bash
curl http://localhost:8000/health
```

### GET /metrics
**Prometheus metrics**

```bash
curl http://localhost:8000/metrics
```

## 💻 Python SDK Usage

```python
import requests

class FraudDetectionClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url

    def check_fraud(self, **kwargs):
        """Check if a transaction is fraudulent."""
        response = requests.post(
            f"{self.base_url}/predict",
            json=kwargs
        )
        return response.json()

    def check_batch(self, transactions):
        """Check multiple transactions."""
        response = requests.post(
            f"{self.base_url}/predict_batch",
            json={"requests": transactions}
        )
        return response.json()

# Usage
client = FraudDetectionClient()

result = client.check_fraud(
    device_id="iPhone_12",
    ip_address="203.0.113.45",
    publisher_id="news_pub"
)

print(f"Fraud: {result['is_fraud']}")
print(f"Score: {result['fraud_score']:.4f}")
```

## 🎯 UI Screenshots

### Live Detection Page
- Real-time fraud analysis
- Interactive input forms
- Fraud risk gauge (0-100%)
- Color-coded results:
  - 🟢 Green: Low risk (0-30%)
  - 🟡 Yellow: Medium risk (30-70%)
  - 🔴 Red: High risk (70-100%)

### Analytics Dashboard
- Line charts for trends
- Pie charts for distribution
- Histograms for latency
- Real-time metrics

### System Info
- Model parameters count
- Feature schema details
- Performance benchmarks
- System capabilities checklist

## 🛠️ Customization

### UI Theme
Edit `ui/streamlit_app.py`:

```python
st.set_page_config(
    page_title="Your Title",
    page_icon="🎯",
    layout="wide"
)
```

### API Metadata
Edit `serving/api.py`:

```python
app = FastAPI(
    title="Your API Title",
    description="Your description",
    version="2.0.0"
)
```

## 📊 Monitoring

### Prometheus + Grafana

```bash
# Start with Docker Compose
cd docker
docker-compose up -d

# Access
# - Grafana: http://localhost:3000 (admin/admin)
# - Prometheus: http://localhost:9091
```

Import dashboard from `monitoring/dashboards/fraud_detection.json`

## 🔧 Troubleshooting

### UI not starting
```bash
# Install dependencies
pip install -r ui/requirements.txt

# Verify installation
streamlit --version
```

### API connection error
```bash
# Check if API is running
curl http://localhost:8000/health

# Check logs
tail -f logs/api.log
```

### Redis connection error
```bash
# Start Redis
docker run -d -p 6379:6379 redis:7-alpine

# Test connection
redis-cli -h localhost -p 6379 ping
```

## 📱 Mobile Access

Access the UI from mobile devices on the same network:

```bash
# Find your local IP
ifconfig | grep "inet " | grep -v 127.0.0.1

# Start UI with external access
streamlit run ui/streamlit_app.py --server.address 0.0.0.0

# Access from mobile
http://YOUR_IP:8501
```

## 🚫 Stop All Services

```bash
./scripts/stop_all.sh
```

Or manually:
```bash
# Stop UI
pkill -f streamlit

# Stop API
pkill -f uvicorn

# Stop Redis
docker stop fraud-redis
```

## 📚 Additional Resources

- **Main README**: `README.md`
- **Implementation Details**: `IMPLEMENTATION_SUMMARY.md`
- **API Code**: `serving/api.py`
- **UI Code**: `ui/streamlit_app.py`

## 💡 Tips

1. **Development**: Use `streamlit run --server.runOnSave true` for auto-reload
2. **Production**: Run behind nginx with SSL
3. **Performance**: Use `--server.maxUploadSize 200` for large batches
4. **Debugging**: Check browser console for errors
5. **Logs**: UI logs are in terminal, API logs in `logs/api.log`

---

**Enjoy the beautiful UI and comprehensive API docs!** 🎉
