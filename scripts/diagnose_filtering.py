#!/usr/bin/env python
"""
Diagnose why all runs are being filtered out
"""

import pandas as pd
import numpy as np

print("="*60)
print("DIAGNOSING FILTERING ISSUE")
print("="*60)

# Load dataset
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Total runs: {len(df)}")

# Check each filter condition
print("\n🔍 CHECKING FILTER CONDITIONS:")
print("-"*40)

# Condition 1: rn_ohm > 0
cond1 = df['rn_ohm'] > 0
print(f"rn_ohm > 0: {cond1.sum()}/{len(df)} runs pass")

# Condition 2: rn_ohm < 10000
cond2 = df['rn_ohm'] < 10000
print(f"rn_ohm < 10000: {cond2.sum()}/{len(df)} runs pass")

# Condition 3: ic_A > 1e-6
cond3 = df['ic_A'] > 1e-6
print(f"ic_A > 1e-6: {cond3.sum()}/{len(df)} runs pass")

# Condition 4: ic_A < 1e-3
cond4 = df['ic_A'] < 1e-3
print(f"ic_A < 1e-3: {cond4.sum()}/{len(df)} runs pass")

# Combined filter
combined = cond1 & cond2 & cond3 & cond4
print(f"\n📊 All conditions combined: {combined.sum()}/{len(df)} runs pass")

# Show the failing runs
if combined.sum() == 0:
    print("\n❌ NO RUNS PASS FILTERING!")
    print("\nSample of runs that FAIL:")
    print(df[['run_id', 'ic_A', 'rn_ohm']].head(10).to_string())
    
    # Check what values are causing failure
    print("\n📊 STATISTICS:")
    print(f"ic_A - min: {df['ic_A'].min():.2e}, max: {df['ic_A'].max():.2e}, mean: {df['ic_A'].mean():.2e}")
    print(f"rn_ohm - min: {df['rn_ohm'].min():.2f}, max: {df['rn_ohm'].max():.2f}, mean: {df['rn_ohm'].mean():.2f}")
    
    # Suggest new filter ranges
    print("\n💡 SUGGESTED FILTER RANGES:")
    print(f"ic_A: {df['ic_A'].quantile(0.1):.2e} - {df['ic_A'].quantile(0.9):.2e}")
    print(f"rn_ohm: {df['rn_ohm'].quantile(0.1):.2f} - {df['rn_ohm'].quantile(0.9):.2f}")
