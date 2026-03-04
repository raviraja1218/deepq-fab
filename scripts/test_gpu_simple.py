#!/usr/bin/env python
"""
Simple GPU test script to avoid segmentation faults
"""

import sys
import torch

print("="*50)
print("Simple GPU Test")
print("="*50)

# Check Python version
print(f"\nPython version: {sys.version}")

# Test PyTorch import
print(f"\nPyTorch version: {torch.__version__}")

# Test CUDA availability
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    
    # Simple tensor test
    try:
        x = torch.randn(100, 100).cuda()
        y = torch.randn(100, 100).cuda()
        z = torch.matmul(x, y)
        print("✓ Tensor operations successful on GPU")
        print(f"  Result shape: {z.shape}")
    except Exception as e:
        print(f"✗ GPU tensor test failed: {e}")
else:
    print("CUDA not available, skipping GPU tests")

print("\n" + "="*50)
