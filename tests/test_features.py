"""Unit tests for feature engineering."""
import pytest
import numpy as np
from features import FraudFeatureEngineer, FraudFeatureSchema, FeatureHasher, NumericalBinner


def test_feature_schema():
    """Test feature schema."""
    schema = FraudFeatureSchema()

    # Check total number of features
    all_features = schema.get_all_features()
    assert len(all_features) == 51

    # Check field dimensions
    field_dims = schema.get_field_dims()
    assert len(field_dims) == 51
    assert all(dim > 0 for dim in field_dims)


def test_feature_hasher():
    """Test feature hashing."""
    # Test consistent hashing
    hash1 = FeatureHasher.hash_string("test", 1000)
    hash2 = FeatureHasher.hash_string("test", 1000)
    assert hash1 == hash2

    # Test bucket range
    hash_val = FeatureHasher.hash_string("test", 100)
    assert 0 <= hash_val < 100


def test_numerical_binner():
    """Test numerical binning."""
    # Test rate binning
    rate = 0.5
    bin_idx = NumericalBinner.bin_rate(rate, num_bins=20)
    assert 0 <= bin_idx < 20

    # Test log scale binning
    value = 100
    bin_idx = NumericalBinner.bin_log_scale(value, num_bins=20)
    assert 0 <= bin_idx < 20


def test_feature_engineer():
    """Test feature engineering."""
    engineer = FraudFeatureEngineer()

    # Create sample data
    data = {
        'device_id': 'device_123',
        'ip_address': '192.168.1.1',
        'publisher_id': 'pub_456',
        'advertiser_id': 'adv_789',
        'country': 'US',
        'os': 'iOS',
        'device_type': 'mobile'
    }

    # Extract features
    features = engineer.extract_features(data)

    # Check output shape
    assert features.shape == (51,)
    assert features.dtype == np.int32

    # Check all values are non-negative
    assert (features >= 0).all()


def test_batch_feature_extraction():
    """Test batch feature extraction."""
    engineer = FraudFeatureEngineer()

    # Create batch of samples
    data_list = [
        {'device_id': f'device_{i}', 'ip_address': f'192.168.1.{i}'}
        for i in range(10)
    ]

    # Extract features
    features = engineer.extract_batch_features(data_list)

    # Check output shape
    assert features.shape == (10, 51)
    assert features.dtype == np.int32


def test_feature_defaults():
    """Test handling of missing values."""
    engineer = FraudFeatureEngineer()

    # Empty data
    data = {}
    features = engineer.extract_features(data)

    # Should not crash and should return valid features
    assert features.shape == (51,)
    assert not np.isnan(features).any()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
