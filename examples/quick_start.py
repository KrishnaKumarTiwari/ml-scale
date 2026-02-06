"""Quick start example for fraud detection."""
import torch
import numpy as np
from pathlib import Path

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import create_model
from features import FraudFeatureEngineer, FraudFeatureSchema
from data import generate_synthetic_data, create_data_loader
from training import FraudDetectionTrainer, create_loss_function


def main():
    """Quick start example."""
    print("=" * 70)
    print("FRAUD DETECTION - QUICK START EXAMPLE")
    print("=" * 70)

    # 1. Create model
    print("\n1. Creating model...")
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    model = create_model(
        field_dims=field_dims,
        model_type='lightweight',
        embed_dim=16,
        mlp_dims=[256, 128]
    )

    model_info = model.get_model_size()
    print(f"   Model size: {model_info['size_mb']:.2f} MB")
    print(f"   Parameters: {model_info['total_params']:,}")

    # 2. Generate synthetic data
    print("\n2. Generating synthetic data...")
    dataset = generate_synthetic_data(
        num_samples=10000,
        num_fields=len(field_dims),
        fraud_rate=0.05,
        labeled_rate=1.0  # All labeled for quick demo
    )
    print(f"   Generated {len(dataset)} samples")

    # Split data
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    from torch.utils.data import random_split
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"   Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # 3. Create data loaders
    print("\n3. Creating data loaders...")
    train_loader = create_data_loader(train_dataset, batch_size=256, shuffle=True)
    val_loader = create_data_loader(val_dataset, batch_size=256, shuffle=False)

    # 4. Setup training
    print("\n4. Setting up training...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   Using device: {device}")

    loss_fn = create_loss_function(loss_type='weighted_bce', pos_weight=10.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)

    # 5. Train model
    print("\n5. Training model (5 epochs)...")
    trainer = FraudDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        checkpoint_dir='./checkpoints_demo',
        log_dir='./logs_demo'
    )

    trainer.train(num_epochs=5, early_stopping_patience=3)

    # 6. Test inference
    print("\n6. Testing inference...")
    model.eval()
    model.set_inference_mode()

    # Create sample features
    feature_engineer = FraudFeatureEngineer()

    sample_data = {
        'device_id': 'test_device_123',
        'ip_address': '192.168.1.100',
        'publisher_id': 'pub_test',
        'advertiser_id': 'adv_test',
        'country': 'US',
        'os': 'iOS',
        'device_type': 'mobile',
        'browser': 'Safari'
    }

    features = feature_engineer.extract_features(sample_data)
    features_tensor = torch.from_numpy(features).unsqueeze(0).long().to(device)

    with torch.no_grad():
        logits = model(features_tensor)
        fraud_prob = torch.sigmoid(logits).item()

    print(f"   Sample prediction:")
    print(f"   Fraud probability: {fraud_prob:.4f}")
    print(f"   Classification: {'FRAUD' if fraud_prob > 0.5 else 'LEGITIMATE'}")

    # 7. Benchmark latency
    print("\n7. Benchmarking latency...")
    import time

    # Warmup
    for _ in range(100):
        with torch.no_grad():
            _ = model(features_tensor)

    if device == 'cuda':
        torch.cuda.synchronize()

    # Benchmark
    latencies = []
    for _ in range(1000):
        start = time.perf_counter()

        with torch.no_grad():
            _ = model(features_tensor)

        if device == 'cuda':
            torch.cuda.synchronize()

        latencies.append((time.perf_counter() - start) * 1000)

    latencies = np.array(latencies)

    print(f"   Mean latency: {np.mean(latencies):.3f} ms")
    print(f"   P95 latency: {np.percentile(latencies, 95):.3f} ms")
    print(f"   P99 latency: {np.percentile(latencies, 99):.3f} ms")

    print("\n" + "=" * 70)
    print("QUICK START COMPLETE!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Train with real data: python training/train.py --data-path your_data.csv")
    print("  2. Optimize model: python serving/optimize.py --checkpoint checkpoints_demo/best_model.pt")
    print("  3. Start API: uvicorn serving.api:app --host 0.0.0.0 --port 8000")
    print("  4. View README.md for full documentation")


if __name__ == '__main__':
    main()
