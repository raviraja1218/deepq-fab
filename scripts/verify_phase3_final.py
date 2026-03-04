#!/usr/bin/env python
"""
Final Phase 3 verification script
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("="*60)
print("PHASE 3 FINAL VERIFICATION")
print("="*60)

# Check leakage-optimized pulse
if Path('results/pulses/qpinn_leakage_optimized.csv').exists():
    df = pd.read_csv('results/pulses/qpinn_leakage_optimized.csv')
    print(f"\n✅ Leakage-optimized pulse: {len(df)} points")
else:
    print(f"\n❌ Leakage-optimized pulse not found")

# Check robust pulse
if Path('results/pulses/qpinn_robust.csv').exists():
    df = pd.read_csv('results/pulses/qpinn_robust.csv')
    print(f"✅ Robust pulse: {len(df)} points")
else:
    print(f"❌ Robust pulse not found")

# Check final results
if Path('results/tables/table_s2_complete_final.csv').exists():
    df = pd.read_csv('results/tables/table_s2_complete_final.csv')
    print(f"\n✅ Table S2 exists: {len(df)} rows")
else:
    print(f"❌ Table S2 not found")

print("\n" + "="*60)
print("Run the optimization scripts to generate missing files:")
print("  python scripts/leakage_optimization_complete.py")
print("  python scripts/robust_optimization_complete.py")
print("="*60)
