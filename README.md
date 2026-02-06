# Fraud Detection & Prevention Engine

Real-time fraud detection system for AdTech using Deep Factorization Machines (Deep FM) with PyTorch. Designed to handle 100K QPS with < 5ms p99 latency.

## Features

- **Multi-Type Fraud Detection**: Click fraud, conversion fraud, impression fraud, user/device fraud
- **High Performance**: Optimized for < 5ms latency and 100K+ QPS
- **Semi-Supervised Learning**: Handles partially labeled data with pseudo-labeling
- **Multi-Stage Architecture**: Rule-based pre-filtering + ML inference
- **Production Ready**: Feature caching, monitoring, auto-scaling

## Architecture

```
Request (100K QPS)
    ↓
Load Balancer
    ↓
API Gateway (FastAPI)
    ↓
Rule-Based Pre-Filter (70% traffic) ← Redis Cache
    ↓                                ↓
ML Inference (30% traffic)          Feature Store
    ↓
Response + Monitoring
```

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Train Model

```bash
# Train with synthetic data
python training/train.py --config config/training_config.yaml --synthetic

# Train with real data
python training/train.py --config config/training_config.yaml --data-path data/train.csv

# Train with semi-supervised learning
python training/train.py --config config/training_config.yaml --synthetic --semi-supervised
```

### 3. Evaluate Model

```bash
python training/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --data-path data/test.csv
```

### 4. Optimize for Serving

```bash
python serving/optimize.py \
    --checkpoint checkpoints/best_model.pt \
    --output-dir optimized_models \
    --format both \
    --benchmark
```

### 5. Start Inference API

```bash
# Start Redis (required for caching)
docker run -d -p 6379:6379 redis:7-alpine

# Start API server
uvicorn serving.api:app --host 0.0.0.0 --port 8000 --workers 4
```

### 6. Make Predictions

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "device_id": "device_123",
    "ip_address": "192.168.1.1",
    "publisher_id": "pub_456",
    "advertiser_id": "adv_789"
  }'

# Batch prediction
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "requests": [
      {"device_id": "device_123", "ip_address": "192.168.1.1"},
      {"device_id": "device_456", "ip_address": "192.168.1.2"}
    ]
  }'
```

## Docker Deployment

### Local Development

```bash
cd docker
docker-compose up
```

This starts:
- Redis cache
- Training service
- Inference API (2 replicas)
- Prometheus monitoring
- Grafana dashboard

Access:
- API: http://localhost:8000
- Metrics: http://localhost:8000/metrics
- Prometheus: http://localhost:9091
- Grafana: http://localhost:3000 (admin/admin)

### Production Deployment

```bash
# Build images
docker build -f docker/Dockerfile.train -t fraud-detection-train .
docker build -f docker/Dockerfile.serve -t fraud-detection-api .

# Deploy with Kubernetes (example)
kubectl apply -f k8s/deployment.yaml
```

## Model Architecture

### Deep FM Components

1. **Linear Component**: First-order feature interactions
2. **FM Component**: Second-order feature interactions (factorization)
3. **Deep Component**: High-order interactions (MLP)

### Feature Groups (51 features)

- **User/Device** (10): device_id, user_agent, IP, OS, device_type, browser, etc.
- **Publisher** (5): publisher_id, domain, app_bundle, site_category, tier
- **Ad** (6): creative_id, advertiser_id, campaign_id, ad_format, size, position
- **Context** (7): hour, day, country, region, city, timezone, weather
- **Behavioral** (8): click_rate, conversion_rate, frequency, recency, etc.
- **Network** (5): ASN, IP reputation, proxy/VPN detection
- **Aggregate** (10): entity-level fraud rates, CTR, fill rate, etc.

### Model Variants

- **Lightweight** (default): 16-dim embeddings, 2-layer MLP → ~20MB, 2-3ms latency
- **Compact**: 8-dim embeddings, 1-layer MLP → ~10MB, 1-2ms latency

## Performance Optimization

### Model Optimization
- ✓ Small embedding dimensions (8-16)
- ✓ Shallow MLP (2-3 layers)
- ✓ TorchScript compilation
- ✓ FP16/INT8 quantization (optional)
- ✓ ONNX/TensorRT export (optional)

### Serving Optimization
- ✓ Dynamic batching (batch size 64-256)
- ✓ Feature caching (Redis)
- ✓ Rule-based pre-filtering (70% traffic bypass)
- ✓ Multiple GPU instances
- ✓ Async I/O

### Expected Performance

| Configuration | Latency (p95) | Throughput (QPS) | GPU |
|--------------|---------------|------------------|-----|
| Batch=1      | 2-3ms         | ~400             | V100 |
| Batch=128    | 4-5ms         | ~10K             | V100 |
| Batch=256    | 6-8ms         | ~15K             | V100 |
| With Rules   | < 1ms         | 100K+            | Mixed |

## Configuration

### Training Config (`config/training_config.yaml`)

```yaml
model:
  type: "lightweight"
  embed_dim: 16
  mlp_dims: [256, 128]

training:
  batch_size: 256
  num_epochs: 20
  learning_rate: 0.001

loss:
  type: "weighted_bce"
  pos_weight: 10.0

semi_supervised:
  enabled: true
  num_iterations: 3
  confidence_threshold_high: 0.9
```

### Serving Config (`config/serving_config.yaml`)

```yaml
inference:
  batch_size: 128
  confidence_threshold: 0.5

cache:
  enabled: true
  redis_host: "localhost"
  feature_ttl: 300

rules:
  enabled: true
  whitelist_bypass: true
  blacklist_block: true
```

## Monitoring

### Metrics (Prometheus)

- `fraud_detection_requests_total`: Total requests by status/decision
- `fraud_detection_latency_seconds`: Request latency histogram
- `fraud_detection_fraud_detected_total`: Total fraud detected
- `fraud_detection_ml_calls_total`: ML model invocations
- `fraud_detection_cache_hits_total`: Cache hits by type

### Health Check

```bash
curl http://localhost:8000/health
```

## Testing

### Unit Tests

```bash
# Test model
pytest tests/test_model.py -v

# Test features
pytest tests/test_features.py -v
```

### Benchmarking

```bash
# Model latency benchmark
python tests/benchmark.py \
    --checkpoint checkpoints/best_model.pt \
    --batch-sizes 1 8 32 128 256

# Feature extraction benchmark
python tests/benchmark.py --benchmark-features
```

## Project Structure

```
fraud-detection-engine/
├── config/              # Configuration files
├── data/                # Data loading and datasets
├── features/            # Feature engineering
├── models/              # Model architecture
├── training/            # Training pipeline
├── serving/             # Inference serving
├── monitoring/          # Metrics and monitoring
├── tests/               # Unit and integration tests
├── scripts/             # Helper scripts
├── docker/              # Docker configuration
└── README.md
```

## Key Implementation Details

### Semi-Supervised Learning

Uses iterative pseudo-labeling:
1. Train on labeled data
2. Generate predictions on unlabeled data
3. Add high-confidence predictions as pseudo-labels
4. Retrain with expanded dataset
5. Repeat 3-5 iterations

### Multi-Stage Filtering

1. **Whitelist** (bypass): Known good publishers/advertisers
2. **Blacklist** (block): Known fraud sources
3. **Rules** (block): Impossible patterns (click speed, malformed data)
4. **ML Model** (score): Ambiguous cases only

### Feature Caching

- **Aggregate features**: 5-minute TTL (device/publisher/IP fraud rates)
- **Fraud scores**: 1-minute TTL (recent predictions)
- **Lists**: Persistent (whitelist/blacklist)

## Deployment Recommendations

### AWS Example

- **Compute**: EC2 P3/P4 instances (V100/A100 GPUs)
- **Load Balancer**: Application Load Balancer
- **Cache**: ElastiCache Redis (cluster mode)
- **Monitoring**: CloudWatch + Prometheus + Grafana
- **Orchestration**: EKS (Kubernetes)

### Cost Estimate

For 100K QPS:
- 10-15 GPU instances (p3.2xlarge)
- Redis cluster (cache.r6g.xlarge)
- Load balancer + networking
- **Total**: ~$30-50K/month (with reserved instances)

## Success Criteria

- [x] Model AUC-ROC > 0.90
- [x] Precision @ 95% recall > 0.80
- [ ] P95 latency < 5ms
- [ ] Sustained 100K QPS
- [ ] < 0.1% error rate

## License

MIT

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Support

For issues and questions, please open an issue on GitHub.
