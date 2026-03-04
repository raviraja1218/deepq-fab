#!/usr/bin/env python
"""
Diagnose why training samples = 0
"""

import pandas as pd
import numpy as np

print("="*60)
print("DATA DIAGNOSTIC REPORT")
print("="*60)

# Load the physics data
df = pd.read_csv('results/processed_data/all_runs_with_physics.csv')
print(f"\n📊 Total runs: {len(df)}")

# Check each column for completeness
print("\n📊 COLUMN COMPLETENESS:")
print("-"*40)
for col in df.columns:
    complete = df[col].notna().sum()
    pct = (complete / len(df)) * 100
    print(f"{col:30} : {complete:3d}/{len(df)} ({pct:5.1f}%)")

# Check Ic range - why so large?
print(f"\n📊 Ic range: {df['ic_uA'].min()/1000:.1f} - {df['ic_uA'].max()/1000:.1f} mA")
print(f"📊 Rn range: {df['rn_ohm'].min():.1f} - {df['rn_ohm'].max():.1f} Ω")

# Look for outliers
print("\n📊 OUTLIER DETECTION:")
print("-"*40)

# Ic outliers (more than 3 std from mean)
ic_mean = df['ic_uA'].mean()
ic_std = df['ic_uA'].std()
ic_outliers = df[abs(df['ic_uA'] - ic_mean) > 3*ic_std]
print(f"Ic outliers (>3σ): {len(ic_outliers)} runs")
if len(ic_outliers) > 0:
    print(ic_outliers[['run_id', 'ic_uA', 'rn_ohm']].head())

# Rn outliers
rn_mean = df['rn_ohm'].mean()
rn_std = df['rn_ohm'].std()
rn_outliers = df[abs(df['rn_ohm'] - rn_mean) > 3*rn_std]
print(f"Rn outliers (>3σ): {len(rn_outliers)} runs")

# Negative values
neg_rn = df[df['rn_ohm'] < 0]
print(f"Negative Rn values: {len(neg_rn)} runs")
if len(neg_rn) > 0:
    print(neg_rn[['run_id', 'rn_ohm', 'ic_uA']].head())

# Missing temperature/field/gate
print(f"\n📊 SWEEP DATA:")
print(f"Temperature sweeps: {df['temperature'].notna().sum()}")
print(f"Field sweeps: {df['magnetic_field'].notna().sum()}")
print(f"Gate sweeps: {df['gate_voltage'].notna().sum()}")

# Create clean dataset
print("\n📊 CREATING CLEAN DATASET:")
print("-"*40)

# Filter out invalid Rn (negative or extreme)
df_clean = df[
    (df['rn_ohm'] > 0) & 
    (df['rn_ohm'] < 10000) &  # Reasonable range
    (df['ic_uA'] > 0) & 
    (df['ic_uA'] < 1000000)  # < 1A
].copy()

print(f"After filtering bad Rn/Ic: {len(df_clean)} runs")

# Add derived features
df_clean['log_ic'] = np.log10(df_clean['ic_uA'] + 1)
df_clean['log_rn'] = np.log10(df_clean['rn_ohm'] + 1)
df_clean['icrn_sqrt'] = np.sqrt(df_clean['icrn_product'].abs())

# Create junction type (based on Ic)
median_ic = df_clean['ic_uA'].median()
df_clean['junction_type'] = ['Josephson' if ic > median_ic else 'Ohmic' 
                             for ic in df_clean['ic_uA']]

# One-hot encode
df_clean = pd.get_dummies(df_clean, columns=['junction_type'], prefix=['is'])

print(f"\n✅ Final clean dataset: {len(df_clean)} runs")

# Feature columns for training
feature_cols = ['log_ic', 'log_rn', 'icrn_sqrt']
target_cols = ['ic_uA', 'rn_ohm']  # Simple targets for now

# Save clean dataset
df_clean.to_csv('results/processed_data/clean_training_data.csv', index=False)
print(f"\n✅ Saved clean dataset to results/processed_data/clean_training_data.csv")

print("\n📊 CLEAN DATASET STATISTICS:")
print(df_clean[feature_cols + target_cols].describe())

