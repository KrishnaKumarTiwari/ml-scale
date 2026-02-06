#!/bin/bash
# Training orchestration script

set -e

echo "=== Fraud Detection Model Training ==="

# Configuration
CONFIG_FILE="${1:-config/training_config.yaml}"
DATA_PATH="${2:-}"
USE_SYNTHETIC="${3:-true}"
SEMI_SUPERVISED="${4:-true}"

echo "Configuration:"
echo "  Config: $CONFIG_FILE"
echo "  Data Path: ${DATA_PATH:-synthetic}"
echo "  Semi-supervised: $SEMI_SUPERVISED"

# Create directories
mkdir -p checkpoints logs data

# Run training
if [ "$USE_SYNTHETIC" = "true" ]; then
    echo "Training with synthetic data..."
    if [ "$SEMI_SUPERVISED" = "true" ]; then
        python training/train.py \
            --config "$CONFIG_FILE" \
            --synthetic \
            --semi-supervised
    else
        python training/train.py \
            --config "$CONFIG_FILE" \
            --synthetic
    fi
else
    echo "Training with real data from $DATA_PATH..."
    if [ "$SEMI_SUPERVISED" = "true" ]; then
        python training/train.py \
            --config "$CONFIG_FILE" \
            --data-path "$DATA_PATH" \
            --semi-supervised
    else
        python training/train.py \
            --config "$CONFIG_FILE" \
            --data-path "$DATA_PATH"
    fi
fi

echo "Training complete! Model saved to checkpoints/"

# Evaluate model
echo "Evaluating model on test set..."
# Note: Requires test data
# python training/evaluate.py \
#     --checkpoint checkpoints/best_model.pt \
#     --data-path "$DATA_PATH"

echo "Done!"
