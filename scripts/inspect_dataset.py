#!/usr/bin/env python
"""
Quick inspection of the InAs Josephson Junction dataset
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

def inspect_dataset(dataset_path):
    """Look through dataset and identify useful files"""
    
    dataset_path = Path(dataset_path).expanduser()
    print(f"\n{'='*60}")
    print(f"Inspecting Dataset: {dataset_path}")
    print(f"{'='*60}\n")
    
    # Find all files
    all_files = list(dataset_path.rglob('*'))
    print(f"Total files: {len(all_files)}")
    
    # Categorize by extension
    extensions = {}
    for f in all_files:
        if f.is_file():
            ext = f.suffix.lower()
            extensions[ext] = extensions.get(ext, 0) + 1
    
    print("\nFile types found:")
    for ext, count in sorted(extensions.items()):
        print(f"  {ext:10} : {count} files")
    
    # Look for data files
    data_extensions = ['.txt', '.csv', '.dat', '.xlsx', '.h5', '.hdf5']
    data_files = []
    for ext in data_extensions:
        data_files.extend(list(dataset_path.rglob(f'*{ext}')))
    
    print(f"\nFound {len(data_files)} potential data files:")
    for f in data_files[:10]:  # Show first 10
        size = f.stat().st_size / 1024  # KB
        print(f"  - {f.name} ({size:.1f} KB)")
    
    # Look for README files
    readmes = list(dataset_path.rglob('README*')) + list(dataset_path.rglob('readme*'))
    if readmes:
        print(f"\nFound {len(readmes)} README files:")
        for r in readmes:
            print(f"  - {r}")
    
    return data_files

if __name__ == "__main__":
    dataset_path = "~/Research/Datasets/Quantum/JosephsonJunction_AFM"
    data_files = inspect_dataset(dataset_path)
    
    print(f"\n{'='*60}")
    print("Next steps:")
    print("1. Read README files to understand column meanings")
    print("2. Load a few data files in Jupyter to see structure")
    print("3. Identify files with: gate voltage sweeps, temperature dependence, magnetic field dependence")
    print(f"{'='*60}")
