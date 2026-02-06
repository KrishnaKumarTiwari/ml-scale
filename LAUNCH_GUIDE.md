# 🚀 Complete Launch Guide - UI & API

## ✨ What You Get

### 🎨 Beautiful Web UI
- **Interactive fraud detection** with real-time predictions
- **Analytics dashboard** with charts and visualizations
- **System monitoring** and performance metrics
- **Live demo** of all features

### 📖 Comprehensive API Documentation
- **Swagger UI** - Interactive API testing at http://localhost:8000/docs
- **ReDoc** - Beautiful documentation at http://localhost:8000/redoc
- **OpenAPI Spec** - Downloadable at http://localhost:8000/openapi.json

---

## 🎯 Quick Start (Choose One)

### Option 1: Launch Everything 🌟 (RECOMMENDED)

```bash
cd /Users/agentkk/Workspace/aionos/ml-scale
./scripts/launch_all.sh
```

**What it does:**
1. ✅ Starts Redis (port 6379)
2. ✅ Starts FastAPI server (port 8000)
3. ✅ Starts Streamlit UI (port 8501)

**Access:**
- Web UI: http://localhost:8501
- Swagger: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

### Option 2: UI Only (No API needed)

```bash
./scripts/launch_ui.sh
```

Opens at: http://localhost:8501

---

### Option 3: API Only (For developers)

```bash
# Start Redis
docker run -d -p 6379:6379 redis:7-alpine

# Start API
uvicorn serving.api:app --port 8000
```

**Access:**
- Swagger: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health: http://localhost:8000/health

---

## 📱 Using the Web UI

### 1. Home Page
Visit http://localhost:8501

**Features:**
- 📊 System metrics (QPS, latency, accuracy)
- 🌟 Key capabilities overview
- 📈 Performance statistics

### 2. Live Fraud Detection

Navigate to **"🔍 Live Detection"** in the sidebar

**How to use:**
1. Fill in transaction details:
   - Device ID (e.g., "iPhone_12_ABC")
   - IP Address (e.g., "203.0.113.45")
   - Publisher ID, Country, etc.

2. Adjust behavioral signals:
   - User click rate (slider 0-1)
   - Device fraud rate (slider 0-1)
   - Publisher fraud rate (slider 0-1)

3. Click **"🔍 Analyze Transaction"**

4. View results:
   - ✅ Classification (FRAUD or LEGITIMATE)
   - 📊 Fraud score (0-1)
   - 💪 Confidence level
   - ⚡ Processing latency
   - 📈 Visual risk gauge

**Example Input:**
```
Device ID: iPhone_12_ABC123
IP Address: 203.0.113.45
Publisher: news_publisher_001
Country: US
OS: iOS
Device Type: mobile
User Click Rate: 0.05 (low risk)
Device Fraud Rate: 0.02 (low risk)
```

**Result:**
```
Classification: LEGITIMATE ✅
Fraud Score: 0.12
Confidence: 76%
Latency: 2.3ms
```

### 3. Analytics Dashboard

Navigate to **"📊 Analytics"**

**Features:**
- Transaction volume over time (line chart)
- Fraud rate trends (line chart)
- Fraud distribution by type (pie chart)
- Response time histogram
- Real-time metrics

### 4. System Information

Navigate to **"⚙️ System Info"**

**View:**
- Model architecture (26.5M parameters)
- Feature schema (all 51 features)
- Performance benchmarks
- System capabilities checklist

---

## 🔌 Using the API

### Swagger UI (Interactive)

1. **Open** http://localhost:8000/docs

2. **Try an endpoint:**
   - Click on **"POST /predict"**
   - Click **"Try it out"**
   - Edit the example JSON:
   ```json
   {
     "device_id": "test_device",
     "ip_address": "192.168.1.1",
     "publisher_id": "pub_123"
   }
   ```
   - Click **"Execute"**

3. **View response:**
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

### ReDoc (Documentation)

1. **Open** http://localhost:8000/redoc

2. **Browse:**
   - Three-column layout
   - All endpoints documented
   - Request/response schemas
   - Code examples

### cURL Examples

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "device_id": "iPhone_12",
    "ip_address": "203.0.113.45",
    "publisher_id": "news_pub",
    "country": "US"
  }'

# Batch prediction
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "requests": [
      {"device_id": "device_1", "ip_address": "1.2.3.4"},
      {"device_id": "device_2", "ip_address": "5.6.7.8"}
    ]
  }'

# Metrics
curl http://localhost:8000/metrics
```

### Python SDK

```python
import requests

# Create client
class FraudClient:
    def __init__(self):
        self.base_url = "http://localhost:8000"

    def check(self, **data):
        response = requests.post(
            f"{self.base_url}/predict",
            json=data
        )
        return response.json()

# Use it
client = FraudClient()

result = client.check(
    device_id="iPhone_12",
    ip_address="203.0.113.45",
    publisher_id="news_pub",
    user_click_rate=0.05,
    device_fraud_rate=0.02
)

print(f"Fraud: {result['is_fraud']}")
print(f"Score: {result['fraud_score']:.4f}")
print(f"Confidence: {result['confidence']:.2%}")
```

---

## 🎨 UI Screenshots & Features

### 1. Home Page
- **Metrics Cards**: QPS, Latency, Fraud Types, Accuracy
- **Feature Grid**: AI Detection, Multi-layer Protection, Performance, Production Ready
- **Quick Stats**: Model size, Parameters, Features, Test coverage

### 2. Live Detection Page
- **Input Forms**: Two-column layout
  - Left: Device information
  - Right: Transaction & behavioral data
- **Real-time Results**:
  - Classification badge
  - Fraud score
  - Confidence meter
  - Latency display
- **Risk Gauge**: 0-100% visual indicator
  - Green (0-30%): Low risk
  - Yellow (30-70%): Medium risk
  - Red (70-100%): High risk
- **Risk Assessment**: Text explanation of the decision

### 3. Analytics Dashboard
- **Line Charts**: Transaction volume and fraud over time
- **Pie Chart**: Fraud type distribution
- **Histogram**: Response time distribution
- **Metrics**: Total transactions, fraud detected, avg rate

### 4. System Info
- **Model Architecture**: Parameters, size, configuration
- **Feature Schema**: Expandable sections for each feature group
- **Performance Table**: Latency and QPS by batch size
- **Capabilities**: Checklist of system features

---

## 🛠️ Troubleshooting

### Issue: Port already in use

```bash
# Find and kill process on port 8000
lsof -ti:8000 | xargs kill -9

# Find and kill process on port 8501
lsof -ti:8501 | xargs kill -9
```

### Issue: Module not found

```bash
# Install UI dependencies
pip install -r ui/requirements.txt

# Install main dependencies
pip install -r requirements.txt
```

### Issue: Redis connection failed

```bash
# Check if Redis is running
docker ps | grep redis

# Start Redis
docker run -d --name fraud-redis -p 6379:6379 redis:7-alpine

# Test connection
redis-cli -h localhost -p 6379 ping
```

### Issue: Model not loading

```bash
# Train a model first
python examples/quick_start.py

# Or use demo model (untrained)
# The system will work but predictions will be random
```

---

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
docker rm fraud-redis
```

---

## 📊 What to Expect

### Performance
- **UI Load Time**: 2-3 seconds
- **Prediction Time**: 2-5ms (displayed in UI)
- **Page Transitions**: Instant
- **Chart Rendering**: < 1 second

### Limitations
- **Untrained Model**: Predictions will be random until trained on real data
- **Synthetic Data**: Analytics shows sample data, not real transactions
- **Single User**: Not load tested for concurrent users

### Production Deployment
For production:
1. Train model on real data
2. Use Gunicorn/uWSGI for API
3. Add authentication
4. Setup HTTPS
5. Use production Redis cluster
6. Enable monitoring (Prometheus/Grafana)

---

## 💡 Tips & Tricks

1. **Development Mode**:
   ```bash
   streamlit run ui/streamlit_app.py --server.runOnSave true
   ```
   Auto-reloads on file changes

2. **Custom Port**:
   ```bash
   streamlit run ui/streamlit_app.py --server.port 8502
   ```

3. **External Access**:
   ```bash
   streamlit run ui/streamlit_app.py --server.address 0.0.0.0
   # Access from other devices: http://YOUR_IP:8501
   ```

4. **Debug Mode**:
   ```bash
   streamlit run ui/streamlit_app.py --server.enableCORS false --logger.level=debug
   ```

5. **Download OpenAPI Spec**:
   ```bash
   curl http://localhost:8000/openapi.json > api_spec.json
   ```

---

## 🎯 Next Steps

1. **Train Model**:
   ```bash
   python training/train.py --data-path your_fraud_data.csv
   ```

2. **Deploy to Production**:
   ```bash
   cd docker
   docker-compose up -d
   ```

3. **Setup Monitoring**:
   - Grafana: http://localhost:3000
   - Prometheus: http://localhost:9091

4. **Read Documentation**:
   - `README.md` - Main documentation
   - `UI_README.md` - UI guide
   - `IMPLEMENTATION_SUMMARY.md` - Technical details

---

## 🎉 Enjoy!

You now have a **beautiful web interface** and **comprehensive API documentation** for your fraud detection system!

**Questions?** Check the documentation or open an issue.

**Want to contribute?** PRs welcome!

---

Made with ❤️ using PyTorch, FastAPI, and Streamlit
