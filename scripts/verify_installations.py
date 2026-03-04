#!/usr/bin/env python
"""
Verify all package installations
"""

import importlib
import sys

packages = [
    ("numpy", "1.24+"),
    ("scipy", "1.10+"),
    ("pandas", "2.0+"),
    ("matplotlib", "3.7+"),
    ("seaborn", "0.12+"),
    ("torch", "2.0+"),
    ("tensorflow", "2.13+"),
    ("sklearn", "1.3+"),
    ("qutip", "4.7+"),
    ("qiskit", "1.0+"),
    ("pennylane", "0.35+"),
    ("cirq", "1.3+"),
    ("h5py", "3.8+"),
    ("tables", "3.8+")
]

print("="*60)
print("Package Installation Verification")
print("="*60)

all_success = True

for package_name, version_req in packages:
    try:
        module = importlib.import_module(package_name)
        version = getattr(module, "__version__", "unknown")
        print(f"✓ {package_name:<15} {version:<10} (required: {version_req})")
    except ImportError as e:
        print(f"✗ {package_name:<15} NOT INSTALLED - {e}")
        all_success = False

print("\n" + "="*60)
if all_success:
    print("✓ All packages installed successfully!")
else:
    print("✗ Some packages are missing. Check above.")
print("="*60)
