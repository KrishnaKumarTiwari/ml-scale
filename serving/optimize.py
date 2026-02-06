"""Model optimization for serving."""
import torch
import torch.nn as nn
from pathlib import Path
import argparse
import time
import numpy as np

from models import create_model
from features import FraudFeatureSchema


class ModelOptimizer:
    """Optimize model for inference."""

    def __init__(self, model: nn.Module, device: str = 'cuda'):
        """
        Args:
            model: Trained model to optimize
            device: Device to run optimization on
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    def to_torchscript(self, save_path: str, method: str = 'trace') -> torch.jit.ScriptModule:
        """
        Convert model to TorchScript.

        Args:
            save_path: Path to save TorchScript model
            method: 'trace' or 'script'

        Returns:
            TorchScript model
        """
        print(f"Converting to TorchScript using {method}...")

        # Set to inference mode
        self.model.set_inference_mode()

        if method == 'trace':
            # Create example input
            schema = FraudFeatureSchema()
            num_fields = schema.get_num_fields()
            example_input = torch.randint(0, 100, (1, num_fields)).to(self.device)

            # Trace model
            traced_model = torch.jit.trace(self.model, example_input)
        elif method == 'script':
            # Script model
            traced_model = torch.jit.script(self.model)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Save
        traced_model.save(save_path)
        print(f"TorchScript model saved to {save_path}")

        return traced_model

    def to_onnx(self, save_path: str, opset_version: int = 14):
        """
        Convert model to ONNX format.

        Args:
            save_path: Path to save ONNX model
            opset_version: ONNX opset version
        """
        print("Converting to ONNX...")

        # Set to inference mode
        self.model.set_inference_mode()

        # Create example input
        schema = FraudFeatureSchema()
        num_fields = schema.get_num_fields()
        example_input = torch.randint(0, 100, (1, num_fields)).to(self.device)

        # Export to ONNX
        torch.onnx.export(
            self.model,
            example_input,
            save_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )

        print(f"ONNX model saved to {save_path}")

    def benchmark_latency(self, batch_size: int = 1, num_iterations: int = 1000) -> dict:
        """
        Benchmark model latency.

        Args:
            batch_size: Batch size for inference
            num_iterations: Number of iterations to run

        Returns:
            Dictionary with latency statistics
        """
        print(f"\nBenchmarking latency (batch_size={batch_size}, iterations={num_iterations})...")

        # Set to inference mode
        self.model.set_inference_mode()

        # Create dummy input
        schema = FraudFeatureSchema()
        num_fields = schema.get_num_fields()
        dummy_input = torch.randint(0, 100, (batch_size, num_fields)).to(self.device)

        # Warmup
        for _ in range(100):
            with torch.no_grad():
                _ = self.model(dummy_input)

        # Synchronize GPU
        if self.device == 'cuda':
            torch.cuda.synchronize()

        # Benchmark
        latencies = []
        for _ in range(num_iterations):
            start = time.perf_counter()

            with torch.no_grad():
                _ = self.model(dummy_input)

            if self.device == 'cuda':
                torch.cuda.synchronize()

            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # Convert to ms

        latencies = np.array(latencies)

        stats = {
            'mean_ms': float(np.mean(latencies)),
            'median_ms': float(np.median(latencies)),
            'p50_ms': float(np.percentile(latencies, 50)),
            'p95_ms': float(np.percentile(latencies, 95)),
            'p99_ms': float(np.percentile(latencies, 99)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies)),
            'std_ms': float(np.std(latencies)),
            'qps': 1000 / np.mean(latencies) * batch_size if batch_size > 0 else 0
        }

        print(f"\nLatency Statistics:")
        print(f"  Mean:   {stats['mean_ms']:.3f} ms")
        print(f"  Median: {stats['median_ms']:.3f} ms")
        print(f"  P95:    {stats['p95_ms']:.3f} ms")
        print(f"  P99:    {stats['p99_ms']:.3f} ms")
        print(f"  QPS:    {stats['qps']:.1f}")

        return stats


def main():
    """Main optimization script."""
    parser = argparse.ArgumentParser(description="Optimize fraud detection model")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output-dir', type=str, default='./optimized_models', help='Output directory')
    parser.add_argument('--format', type=str, choices=['torchscript', 'onnx', 'both'], default='both')
    parser.add_argument('--device', type=str, default='cuda', help='Device to run on')
    parser.add_argument('--benchmark', action='store_true', help='Benchmark latency')
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print("Loading model...")
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()

    model = create_model(field_dims=field_dims, model_type='lightweight')

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")

    # Create optimizer
    optimizer = ModelOptimizer(model, args.device)

    # Convert to TorchScript
    if args.format in ['torchscript', 'both']:
        torchscript_path = output_dir / 'model_torchscript.pt'
        optimizer.to_torchscript(str(torchscript_path), method='trace')

    # Convert to ONNX
    if args.format in ['onnx', 'both']:
        onnx_path = output_dir / 'model.onnx'
        optimizer.to_onnx(str(onnx_path))

    # Benchmark
    if args.benchmark:
        print("\n" + "=" * 60)
        print("LATENCY BENCHMARKS")
        print("=" * 60)

        for batch_size in [1, 8, 32, 128, 256]:
            print(f"\nBatch Size: {batch_size}")
            stats = optimizer.benchmark_latency(batch_size=batch_size, num_iterations=1000)

    print("\nOptimization complete!")


if __name__ == '__main__':
    main()
