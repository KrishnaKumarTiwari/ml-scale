"""Performance benchmarking script."""
import torch
import time
import numpy as np
import argparse
from pathlib import Path

from models import create_model
from features import FraudFeatureSchema, FraudFeatureEngineer


def benchmark_model_latency(
    model: torch.nn.Module,
    batch_size: int,
    num_iterations: int,
    device: str
) -> dict:
    """
    Benchmark model inference latency.

    Args:
        model: Model to benchmark
        batch_size: Batch size
        num_iterations: Number of iterations
        device: Device to run on

    Returns:
        Dictionary with latency statistics
    """
    model.eval()
    model.to(device)

    schema = FraudFeatureSchema()
    num_fields = schema.get_num_fields()

    # Create dummy input
    dummy_input = torch.randint(0, 100, (batch_size, num_fields)).to(device)

    # Warmup
    print(f"Warming up (100 iterations)...")
    for _ in range(100):
        with torch.no_grad():
            _ = model(dummy_input)

    if device == 'cuda':
        torch.cuda.synchronize()

    # Benchmark
    print(f"Benchmarking (batch_size={batch_size}, iterations={num_iterations})...")
    latencies = []

    for _ in range(num_iterations):
        start = time.perf_counter()

        with torch.no_grad():
            _ = model(dummy_input)

        if device == 'cuda':
            torch.cuda.synchronize()

        end = time.perf_counter()
        latencies.append((end - start) * 1000)  # ms

    latencies = np.array(latencies)

    # Calculate statistics
    stats = {
        'batch_size': batch_size,
        'mean_ms': float(np.mean(latencies)),
        'median_ms': float(np.median(latencies)),
        'p50_ms': float(np.percentile(latencies, 50)),
        'p95_ms': float(np.percentile(latencies, 95)),
        'p99_ms': float(np.percentile(latencies, 99)),
        'min_ms': float(np.min(latencies)),
        'max_ms': float(np.max(latencies)),
        'std_ms': float(np.std(latencies)),
        'qps': (1000 / np.mean(latencies)) * batch_size
    }

    return stats


def benchmark_feature_extraction(num_samples: int = 10000) -> dict:
    """
    Benchmark feature extraction speed.

    Args:
        num_samples: Number of samples to process

    Returns:
        Dictionary with timing statistics
    """
    engineer = FraudFeatureEngineer()

    # Create sample data
    data_list = [
        {
            'device_id': f'device_{i}',
            'ip_address': f'192.168.1.{i % 256}',
            'publisher_id': f'pub_{i % 1000}',
        }
        for i in range(num_samples)
    ]

    # Benchmark
    start = time.perf_counter()
    features = engineer.extract_batch_features(data_list)
    end = time.perf_counter()

    total_time = end - start
    samples_per_sec = num_samples / total_time

    return {
        'num_samples': num_samples,
        'total_time_ms': total_time * 1000,
        'time_per_sample_ms': (total_time / num_samples) * 1000,
        'samples_per_sec': samples_per_sec
    }


def print_benchmark_results(results: dict):
    """Print formatted benchmark results."""
    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)

    if 'batch_size' in results:
        # Model latency results
        print(f"\nBatch Size: {results['batch_size']}")
        print(f"\nLatency Statistics:")
        print(f"  Mean:   {results['mean_ms']:>8.3f} ms")
        print(f"  Median: {results['median_ms']:>8.3f} ms")
        print(f"  P50:    {results['p50_ms']:>8.3f} ms")
        print(f"  P95:    {results['p95_ms']:>8.3f} ms")
        print(f"  P99:    {results['p99_ms']:>8.3f} ms")
        print(f"  Min:    {results['min_ms']:>8.3f} ms")
        print(f"  Max:    {results['max_ms']:>8.3f} ms")
        print(f"  Std:    {results['std_ms']:>8.3f} ms")
        print(f"\nThroughput:")
        print(f"  QPS:    {results['qps']:>8.1f}")
    else:
        # Feature extraction results
        print(f"\nFeature Extraction Performance:")
        print(f"  Samples:           {results['num_samples']:,}")
        print(f"  Total Time:        {results['total_time_ms']:.2f} ms")
        print(f"  Time per Sample:   {results['time_per_sample_ms']:.4f} ms")
        print(f"  Samples per Sec:   {results['samples_per_sec']:.1f}")

    print("\n" + "=" * 70)


def main():
    """Main benchmark script."""
    parser = argparse.ArgumentParser(description="Benchmark fraud detection model")
    parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run on')
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 8, 32, 128, 256])
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--benchmark-features', action='store_true', help='Benchmark feature extraction')
    args = parser.parse_args()

    if args.benchmark_features:
        print("\nBenchmarking Feature Extraction...")
        results = benchmark_feature_extraction(num_samples=10000)
        print_benchmark_results(results)
        return

    if not args.checkpoint:
        print("Error: --checkpoint required for model benchmarking")
        return

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    model = create_model(field_dims=field_dims, model_type='lightweight')
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.set_inference_mode()

    # Run benchmarks for different batch sizes
    for batch_size in args.batch_sizes:
        results = benchmark_model_latency(
            model,
            batch_size,
            args.iterations,
            args.device
        )
        print_benchmark_results(results)

        # Check if meeting latency requirements
        if batch_size == 1:
            if results['p99_ms'] < 5:
                print("✓ Meeting < 5ms p99 latency requirement for single request")
            else:
                print("✗ NOT meeting < 5ms p99 latency requirement")


if __name__ == '__main__':
    main()
