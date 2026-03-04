import torch
import qutip
import numpy as np

print("="*50)
print("GPU Availability Test")
print("="*50)

# Test PyTorch GPU
print("\n1. PyTorch GPU Test:")
print(f"   PyTorch version: {torch.__version__}")
print(f"   CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPU device: {torch.cuda.get_device_name(0)}")
    print(f"   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Test QuTiP GPU
print("\n2. QuTiP GPU Test:")
print(f"   QuTiP version: {qutip.__version__}")
print(f"   GPU support: {qutip.settings.has_gpu}")

# Simple tensor test
if torch.cuda.is_available():
    print("\n3. Simple Tensor Test:")
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.matmul(x, y)
    print(f"   Matrix multiplication successful on GPU")
    print(f"   Result shape: {z.shape}")
    print(f"   Memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

print("\n" + "="*50)
