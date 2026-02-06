"""Unit tests for model components."""
import pytest
import torch
from models import LightweightDeepFM, CompactDeepFM, create_model
from features import FraudFeatureSchema


def test_model_creation():
    """Test model creation."""
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    model = create_model(field_dims, model_type='lightweight')
    assert model is not None
    assert isinstance(model, LightweightDeepFM)


def test_model_forward_pass():
    """Test model forward pass."""
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()
    num_fields = len(field_dims)

    model = create_model(field_dims, model_type='lightweight')
    model.eval()

    # Create dummy input
    batch_size = 4
    x = torch.randint(0, 100, (batch_size, num_fields))

    # Forward pass
    with torch.no_grad():
        output = model(x)

    assert output.shape == (batch_size, 1)
    assert not torch.isnan(output).any()


def test_model_predict_proba():
    """Test probability prediction."""
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()
    num_fields = len(field_dims)

    model = create_model(field_dims, model_type='lightweight')
    model.eval()

    x = torch.randint(0, 100, (4, num_fields))

    with torch.no_grad():
        probs = model.predict_proba(x)

    assert probs.shape == (4, 1)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_compact_model():
    """Test compact model variant."""
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    model = create_model(field_dims, model_type='compact')
    assert isinstance(model, CompactDeepFM)

    model_size = model.get_model_size()
    assert model_size['size_mb'] < 20  # Compact model should be small


def test_model_inference_mode():
    """Test inference mode optimization."""
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    model = create_model(field_dims, model_type='lightweight')
    model.set_inference_mode()

    # Check dropout is disabled
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            assert module.p == 0.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
