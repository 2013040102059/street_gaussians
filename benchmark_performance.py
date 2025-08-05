#!/usr/bin/env python3
"""
Performance Benchmark Script for Street Gaussians

This script helps measure the performance improvements from the optimizations.
Run this script before and after applying optimizations to compare performance.
"""

import torch
import time
import argparse
import os
import sys
from contextlib import contextmanager
import psutil
import gc

# Try to import the optimized modules
try:
    from lib.models.street_gaussian_model import StreetGaussianModel
    from lib.models.street_gaussian_renderer import StreetGaussianRenderer
    from lib.datasets.dataset import Dataset
    from lib.models.scene import Scene
    from lib.config import cfg
    from lib.utils.data_utils import batch_to_device, optimize_tensor_dtype
    HAS_MODULES = True
except ImportError:
    HAS_MODULES = False
    print("Warning: Could not import Street Gaussians modules. Some benchmarks will be skipped.")

try:
    from torch.cuda.amp import autocast, GradScaler
    HAS_AMP = True
except ImportError:
    HAS_AMP = False

@contextmanager
def timer(description):
    """Context manager for timing operations."""
    print(f"⏱️  {description}...")
    start = time.time()
    try:
        yield
    finally:
        end = time.time()
        print(f"✅ {description}: {(end - start)*1000:.2f} ms")

def get_gpu_memory():
    """Get current GPU memory usage."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3  # GB
    return 0

def benchmark_tensor_operations():
    """Benchmark basic tensor operations."""
    print("\n🔧 Benchmarking Tensor Operations")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test different tensor sizes
    sizes = [(1000, 1000), (2000, 2000), (4000, 4000)]
    
    for size in sizes:
        print(f"\nTensor size: {size[0]}x{size[1]}")
        
        # Test FP32 operations
        with timer(f"FP32 matrix multiplication"):
            a = torch.randn(size, dtype=torch.float32, device=device)
            b = torch.randn(size, dtype=torch.float32, device=device)
            c = torch.mm(a, b)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
        
        # Test FP16 operations (if available)
        if device.type == 'cuda' and HAS_AMP:
            with timer(f"FP16 matrix multiplication"):
                with autocast():
                    a_fp16 = a.half()
                    b_fp16 = b.half()
                    c_fp16 = torch.mm(a_fp16, b_fp16)
                    torch.cuda.synchronize()
        
        # Clean up
        del a, b, c
        if device.type == 'cuda':
            torch.cuda.empty_cache()

def benchmark_data_transfers():
    """Benchmark data transfer operations."""
    print("\n📡 Benchmarking Data Transfers")
    print("=" * 50)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping data transfer benchmarks")
        return
    
    device = torch.device('cuda')
    sizes = [1000000, 10000000, 50000000]  # Different data sizes
    
    for size in sizes:
        print(f"\nData size: {size} elements")
        
        # CPU data
        cpu_data = torch.randn(size)
        
        # Test standard transfer
        with timer("Standard .cuda() transfer"):
            gpu_data1 = cpu_data.cuda()
            torch.cuda.synchronize()
        
        # Test optimized transfer
        with timer("Optimized .to(device, non_blocking=True)"):
            gpu_data2 = cpu_data.to(device, non_blocking=True)
            torch.cuda.synchronize()
        
        # Test with pinned memory
        cpu_data_pinned = cpu_data.pin_memory()
        with timer("Pinned memory transfer"):
            gpu_data3 = cpu_data_pinned.to(device, non_blocking=True)
            torch.cuda.synchronize()
        
        # Clean up
        del cpu_data, gpu_data1, gpu_data2, gpu_data3, cpu_data_pinned
        torch.cuda.empty_cache()

def benchmark_mixed_precision():
    """Benchmark mixed precision training simulation."""
    print("\n🎯 Benchmarking Mixed Precision")
    print("=" * 50)
    
    if not torch.cuda.is_available() or not HAS_AMP:
        print("Mixed precision not available, skipping")
        return
    
    device = torch.device('cuda')
    batch_size = 32
    input_size = 1024
    hidden_size = 2048
    
    # Create a simple model
    model = torch.nn.Sequential(
        torch.nn.Linear(input_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, 1)
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters())
    scaler = GradScaler()
    
    # Generate data
    x = torch.randn(batch_size, input_size, device=device)
    target = torch.randn(batch_size, 1, device=device)
    
    # Benchmark FP32 training
    model.float()
    iterations = 100
    
    with timer(f"FP32 training ({iterations} iterations)"):
        for _ in range(iterations):
            optimizer.zero_grad()
            output = model(x)
            loss = torch.nn.functional.mse_loss(output, target)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
    
    # Benchmark FP16 training
    with timer(f"Mixed precision training ({iterations} iterations)"):
        for _ in range(iterations):
            optimizer.zero_grad()
            with autocast():
                output = model(x)
                loss = torch.nn.functional.mse_loss(output, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        torch.cuda.synchronize()

def benchmark_memory_usage():
    """Benchmark memory usage patterns."""
    print("\n💾 Benchmarking Memory Usage")
    print("=" * 50)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping memory benchmarks")
        return
    
    device = torch.device('cuda')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    initial_memory = get_gpu_memory()
    print(f"Initial GPU memory: {initial_memory:.2f} GB")
    
    # Test memory allocation patterns
    tensors = []
    
    with timer("Allocating tensors (inefficient pattern)"):
        for i in range(100):
            # Inefficient: multiple small allocations
            tensor = torch.randn(1000, 1000, device=device)
            tensors.append(tensor)
    
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Peak memory after allocation: {peak_memory:.2f} GB")
    
    # Clean up
    del tensors
    torch.cuda.empty_cache()
    
    # Test optimized allocation
    with timer("Allocating tensors (efficient pattern)"):
        # More efficient: single large allocation
        large_tensor = torch.randn(100 * 1000 * 1000, device=device)
    
    efficient_memory = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Memory with efficient allocation: {efficient_memory:.2f} GB")
    
    del large_tensor
    torch.cuda.empty_cache()

def benchmark_rendering_pipeline():
    """Benchmark the rendering pipeline if modules are available."""
    if not HAS_MODULES:
        print("\n⚠️  Street Gaussians modules not available, skipping rendering benchmark")
        return
    
    print("\n🎨 Benchmarking Rendering Pipeline")
    print("=" * 50)
    
    try:
        # This would require actual scene data, so we'll simulate
        print("Rendering pipeline benchmark would require actual scene data.")
        print("Run with real data using:")
        print("python render.py --config configs/performance_optimized.yaml eval.measure_times=true")
    except Exception as e:
        print(f"Could not run rendering benchmark: {e}")

def print_system_info():
    """Print system information."""
    print("\n💻 System Information")
    print("=" * 50)
    
    # CPU info
    print(f"CPU: {psutil.cpu_count()} cores")
    print(f"RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")
    
    # GPU info
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
    else:
        print("GPU: Not available")
    
    # PyTorch info
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Mixed Precision Available: {HAS_AMP}")

def main():
    parser = argparse.ArgumentParser(description="Benchmark Street Gaussians performance")
    parser.add_argument("--skip-tensor", action="store_true", help="Skip tensor operation benchmarks")
    parser.add_argument("--skip-transfer", action="store_true", help="Skip data transfer benchmarks")
    parser.add_argument("--skip-mixed", action="store_true", help="Skip mixed precision benchmarks")
    parser.add_argument("--skip-memory", action="store_true", help="Skip memory usage benchmarks")
    parser.add_argument("--skip-rendering", action="store_true", help="Skip rendering pipeline benchmarks")
    
    args = parser.parse_args()
    
    print("🚀 Street Gaussians Performance Benchmark")
    print("=" * 50)
    
    print_system_info()
    
    if not args.skip_tensor:
        benchmark_tensor_operations()
    
    if not args.skip_transfer:
        benchmark_data_transfers()
    
    if not args.skip_mixed:
        benchmark_mixed_precision()
    
    if not args.skip_memory:
        benchmark_memory_usage()
    
    if not args.skip_rendering:
        benchmark_rendering_pipeline()
    
    print("\n✅ Benchmark completed!")
    print("\nTo compare performance:")
    print("1. Run this script before applying optimizations")
    print("2. Apply the performance optimizations")
    print("3. Run this script again")
    print("4. Compare the timing results")

if __name__ == "__main__":
    main()