#!/bin/bash
# Model deployment script

set -e

echo "=== Fraud Detection Model Deployment ==="

CHECKPOINT="${1:-checkpoints/best_model.pt}"
OUTPUT_DIR="${2:-optimized_models}"

echo "Checkpoint: $CHECKPOINT"
echo "Output Directory: $OUTPUT_DIR"

# Optimize model
echo "Optimizing model for serving..."
python serving/optimize.py \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --format both \
    --benchmark

echo "Model optimization complete!"
echo "Optimized models saved to $OUTPUT_DIR"

# Run benchmarks
echo "Running performance benchmarks..."
python tests/benchmark.py \
    --checkpoint "$CHECKPOINT" \
    --batch-sizes 1 8 32 128 256 \
    --iterations 1000

echo "Deployment preparation complete!"
