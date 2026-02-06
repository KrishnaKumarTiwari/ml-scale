#!/usr/bin/env python3
"""Verification script to test the fraud detection implementation."""
import sys
from pathlib import Path
import traceback

# Color output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'


def print_success(msg):
    print(f"{Colors.GREEN}✓{Colors.END} {msg}")


def print_error(msg):
    print(f"{Colors.RED}✗{Colors.END} {msg}")


def print_info(msg):
    print(f"{Colors.BLUE}ℹ{Colors.END} {msg}")


def print_warning(msg):
    print(f"{Colors.YELLOW}⚠{Colors.END} {msg}")


def test_imports():
    """Test that all modules can be imported."""
    print("\n" + "=" * 70)
    print("1. Testing Imports")
    print("=" * 70)

    modules = [
        ('models', ['LightweightDeepFM', 'CompactDeepFM', 'create_model']),
        ('features', ['FraudFeatureEngineer', 'FraudFeatureSchema']),
        ('data', ['FraudDetectionDataset', 'generate_synthetic_data']),
        ('training', ['FraudDetectionTrainer', 'create_loss_function']),
        ('serving', ['FraudRuleEngine', 'FeatureCache']),
    ]

    all_passed = True

    for module_name, classes in modules:
        try:
            module = __import__(module_name)
            for class_name in classes:
                if hasattr(module, class_name):
                    print_success(f"{module_name}.{class_name}")
                else:
                    print_error(f"{module_name}.{class_name} not found")
                    all_passed = False
        except Exception as e:
            print_error(f"Failed to import {module_name}: {e}")
            all_passed = False

    return all_passed


def test_model_creation():
    """Test model creation."""
    print("\n" + "=" * 70)
    print("2. Testing Model Creation")
    print("=" * 70)

    try:
        from models import create_model
        from features import FraudFeatureSchema

        schema = FraudFeatureSchema()
        field_dims = schema.get_field_dims()

        # Test lightweight model
        model = create_model(field_dims, model_type='lightweight')
        print_success(f"Lightweight model created")

        model_info = model.get_model_size()
        print_info(f"  Parameters: {model_info['total_params']:,}")
        print_info(f"  Size: {model_info['size_mb']:.2f} MB")

        # Test compact model
        compact_model = create_model(field_dims, model_type='compact')
        compact_info = compact_model.get_model_size()
        print_success(f"Compact model created")
        print_info(f"  Parameters: {compact_info['total_params']:,}")
        print_info(f"  Size: {compact_info['size_mb']:.2f} MB")

        return True
    except Exception as e:
        print_error(f"Model creation failed: {e}")
        traceback.print_exc()
        return False


def test_forward_pass():
    """Test model forward pass."""
    print("\n" + "=" * 70)
    print("3. Testing Model Forward Pass")
    print("=" * 70)

    try:
        import torch
        from models import create_model
        from features import FraudFeatureSchema

        schema = FraudFeatureSchema()
        field_dims = schema.get_field_dims()
        num_fields = len(field_dims)

        model = create_model(field_dims, model_type='lightweight')
        model.eval()

        # Test single sample - use proper feature indices within cardinality
        x = torch.zeros((1, num_fields), dtype=torch.long)
        for i in range(num_fields):
            x[0, i] = torch.randint(0, min(field_dims[i], 100), (1,)).item()

        with torch.no_grad():
            output = model(x)

        assert output.shape == (1, 1), f"Expected shape (1, 1), got {output.shape}"
        print_success("Single sample forward pass")

        # Test batch - use proper feature indices
        x = torch.zeros((32, num_fields), dtype=torch.long)
        for i in range(num_fields):
            x[:, i] = torch.randint(0, min(field_dims[i], 100), (32,))

        with torch.no_grad():
            output = model(x)

        assert output.shape == (32, 1), f"Expected shape (32, 1), got {output.shape}"
        print_success("Batch forward pass")

        # Test probability prediction
        with torch.no_grad():
            probs = model.predict_proba(x)

        assert (probs >= 0).all() and (probs <= 1).all(), "Probabilities out of range"
        print_success("Probability prediction")

        return True
    except Exception as e:
        print_error(f"Forward pass failed: {e}")
        traceback.print_exc()
        return False


def test_feature_engineering():
    """Test feature engineering."""
    print("\n" + "=" * 70)
    print("4. Testing Feature Engineering")
    print("=" * 70)

    try:
        from features import FraudFeatureEngineer, FraudFeatureSchema

        engineer = FraudFeatureEngineer()
        schema = FraudFeatureSchema()

        # Test single sample
        sample_data = {
            'device_id': 'test_device',
            'ip_address': '192.168.1.1',
            'publisher_id': 'pub_123',
            'advertiser_id': 'adv_456',
            'country': 'US',
            'os': 'iOS'
        }

        features = engineer.extract_features(sample_data)
        expected_length = schema.get_num_fields()

        assert features.shape == (expected_length,), f"Expected {expected_length} features, got {features.shape}"
        print_success(f"Single sample feature extraction ({expected_length} features)")

        # Test batch
        batch_data = [sample_data.copy() for _ in range(10)]
        batch_features = engineer.extract_batch_features(batch_data)

        assert batch_features.shape == (10, expected_length), f"Expected (10, {expected_length}), got {batch_features.shape}"
        print_success("Batch feature extraction")

        # Test missing values
        empty_data = {}
        features = engineer.extract_features(empty_data)
        assert features.shape == (expected_length,), "Failed to handle missing values"
        print_success("Handle missing values")

        return True
    except Exception as e:
        print_error(f"Feature engineering failed: {e}")
        traceback.print_exc()
        return False


def test_dataset():
    """Test dataset creation."""
    print("\n" + "=" * 70)
    print("5. Testing Dataset")
    print("=" * 70)

    try:
        from data import generate_synthetic_data, create_data_loader

        # Generate synthetic data
        dataset = generate_synthetic_data(
            num_samples=1000,
            num_fields=51,
            fraud_rate=0.05,
            labeled_rate=0.3
        )

        print_success(f"Generated {len(dataset)} synthetic samples")

        # Test data loader
        loader = create_data_loader(dataset, batch_size=32, shuffle=True)
        print_success(f"Created data loader with {len(loader)} batches")

        # Test iteration
        features, labels, is_labeled = next(iter(loader))
        print_success(f"Loaded batch: features={features.shape}, labels={labels.shape}")

        return True
    except Exception as e:
        print_error(f"Dataset test failed: {e}")
        traceback.print_exc()
        return False


def test_rule_engine():
    """Test rule engine."""
    print("\n" + "=" * 70)
    print("6. Testing Rule Engine")
    print("=" * 70)

    try:
        from serving import FraudRuleEngine

        engine = FraudRuleEngine()

        # Test whitelisting
        engine.add_to_whitelist(publisher_id='good_pub')
        decision, reason = engine.evaluate({'publisher_id': 'good_pub'})
        assert decision == 'bypass', f"Expected bypass, got {decision}"
        print_success("Whitelist check")

        # Test blacklisting
        engine.add_to_blacklist(ip='1.2.3.4')
        decision, reason = engine.evaluate({'ip_address': '1.2.3.4'})
        assert decision == 'block', f"Expected block, got {decision}"
        print_success("Blacklist check")

        # Test impossible patterns
        decision, reason = engine.evaluate({'time_since_last_click': 0.05})
        assert decision == 'block', f"Expected block for impossible click speed"
        print_success("Impossible pattern detection")

        # Test normal case
        decision, reason = engine.evaluate({'device_id': 'normal_device'})
        assert decision == 'allow', f"Expected allow, got {decision}"
        print_success("Normal case (allow)")

        return True
    except Exception as e:
        print_error(f"Rule engine test failed: {e}")
        traceback.print_exc()
        return False


def test_loss_functions():
    """Test loss functions."""
    print("\n" + "=" * 70)
    print("7. Testing Loss Functions")
    print("=" * 70)

    try:
        import torch
        from training import create_loss_function, FocalLoss, WeightedBCELoss

        # Test BCE
        loss_fn = create_loss_function('bce')
        logits = torch.randn(10, 1)
        targets = torch.randint(0, 2, (10, 1)).float()
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0, "Loss should be non-negative"
        print_success("BCE loss")

        # Test Weighted BCE
        loss_fn = create_loss_function('weighted_bce', pos_weight=10.0)
        loss = loss_fn(logits, targets)
        print_success("Weighted BCE loss")

        # Test Focal Loss
        loss_fn = create_loss_function('focal', focal_alpha=0.25, focal_gamma=2.0)
        loss = loss_fn(logits, targets)
        print_success("Focal loss")

        return True
    except Exception as e:
        print_error(f"Loss function test failed: {e}")
        traceback.print_exc()
        return False


def print_summary(results):
    """Print test summary."""
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    total = len(results)
    passed = sum(results.values())

    for test_name, result in results.items():
        status = f"{Colors.GREEN}PASSED{Colors.END}" if result else f"{Colors.RED}FAILED{Colors.END}"
        print(f"  {test_name}: {status}")

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print(f"\n{Colors.GREEN}✓ ALL TESTS PASSED!{Colors.END}")
        print("\nYou can now:")
        print("  1. Run quick start: python examples/quick_start.py")
        print("  2. Train model: python training/train.py --synthetic")
        print("  3. View README.md for full documentation")
        return True
    else:
        print(f"\n{Colors.RED}✗ SOME TESTS FAILED{Colors.END}")
        print("\nPlease check the errors above and fix them.")
        return False


def main():
    """Run all tests."""
    print(f"{Colors.BLUE}")
    print("=" * 70)
    print("FRAUD DETECTION ENGINE - IMPLEMENTATION VERIFICATION")
    print("=" * 70)
    print(f"{Colors.END}")

    results = {
        'Imports': test_imports(),
        'Model Creation': test_model_creation(),
        'Forward Pass': test_forward_pass(),
        'Feature Engineering': test_feature_engineering(),
        'Dataset': test_dataset(),
        'Rule Engine': test_rule_engine(),
        'Loss Functions': test_loss_functions(),
    }

    success = print_summary(results)
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
