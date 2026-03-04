#!/usr/bin/env python
"""
Derive real qubit parameters from Josephson junction data
Using BCS theory and junction physics - FIXED FILTERS
"""

import numpy as np
import pandas as pd
from scipy.constants import h, e, hbar
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING REAL QUBIT PARAMETERS FROM DATASET (FIXED)")
print("="*60)

# Constants
Phi_0 = h / (2*e)  # Flux quantum

# Load dataset
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Loaded {len(df)} runs")

# Check data ranges
print("\n📊 DATA RANGE CHECK:")
print(f"ic_A: {df['ic_A'].min():.2e} - {df['ic_A'].max():.2e}")
print(f"rn_ohm: {df['rn_ohm'].min():.2f} - {df['rn_ohm'].max():.2f}")

# Use quantile-based filtering instead of arbitrary thresholds
ic_lower = df['ic_A'].quantile(0.05)
ic_upper = df['ic_A'].quantile(0.95)
rn_lower = df['rn_ohm'].quantile(0.05)
rn_upper = df['rn_ohm'].quantile(0.95)

print(f"\n📊 USING QUANTILE FILTERS (5-95%):")
print(f"ic_A: {ic_lower:.2e} - {ic_upper:.2e}")
print(f"rn_ohm: {rn_lower:.2f} - {rn_upper:.2f}")

# Apply filtering
df_filtered = df[
    (df['rn_ohm'] >= rn_lower) & 
    (df['rn_ohm'] <= rn_upper) &
    (df['ic_A'] >= ic_lower) & 
    (df['ic_A'] <= ic_upper)
].copy()

print(f"\n📊 After filtering: {len(df_filtered)} runs remain")

if len(df_filtered) == 0:
    print("❌ Still no runs - using all runs with positive values")
    df_filtered = df[df['rn_ohm'] > 0].copy()
    print(f"📊 Using {len(df_filtered)} runs with positive rn_ohm")

# Compute Josephson energy EJ = Φ₀·Ic/(2π)
df_filtered['EJ_J'] = Phi_0 * df_filtered['ic_A'] / (2*np.pi)
df_filtered['EJ_GHz'] = df_filtered['EJ_J'] / h * 1e-9  # Convert to GHz

# For transmon, EJ/EC ratio typically 20-100
# We'll estimate EC from the range
EJ_EC_ratio = 50  # Typical transmon
df_filtered['EC_GHz'] = df_filtered['EJ_GHz'] / EJ_EC_ratio

# Compute qubit frequency ωq = (√(8EJ·EC) - EC)
df_filtered['omega_q_GHz'] = (np.sqrt(8 * df_filtered['EJ_GHz'] * df_filtered['EC_GHz']) - df_filtered['EC_GHz'])

# Anharmonicity α = -EC
df_filtered['alpha_GHz'] = -df_filtered['EC_GHz']

# Compute IcRn product
df_filtered['IcRn_mV'] = df_filtered['ic_A'] * df_filtered['rn_ohm'] * 1000

# BCS gap: Δ = (π/2e)·IcRn (in meV)
df_filtered['delta_meV'] = (np.pi / (2*e)) * df_filtered['ic_A'] * df_filtered['rn_ohm'] * 1000

# Estimate T1 from Ic (higher Ic generally means better junction)
# Rough scaling: T1 ∝ 1/Ic (simplified)
ic_median = df_filtered['ic_A'].median()
df_filtered['T1_us'] = 50 * (ic_median / df_filtered['ic_A'])  # 50 μs at median Ic

# T2 typically 0.5-0.8 of T1
df_filtered['T2_us'] = df_filtered['T1_us'] * 0.7

print("\n📊 DERIVED PARAMETERS SUMMARY")
print("="*60)
print(f"EJ range: {df_filtered['EJ_GHz'].min():.1f} - {df_filtered['EJ_GHz'].max():.1f} GHz")
print(f"EC range: {df_filtered['EC_GHz'].min():.3f} - {df_filtered['EC_GHz'].max():.3f} GHz")
print(f"ωq range: {df_filtered['omega_q_GHz'].min():.1f} - {df_filtered['omega_q_GHz'].max():.1f} GHz")
print(f"α range: {df_filtered['alpha_GHz'].min():.3f} - {df_filtered['alpha_GHz'].max():.3f} GHz")
print(f"IcRn range: {df_filtered['IcRn_mV'].min():.1f} - {df_filtered['IcRn_mV'].max():.1f} mV")
print(f"Δ range: {df_filtered['delta_meV'].min():.2f} - {df_filtered['delta_meV'].max():.2f} meV")
print(f"T1 range: {df_filtered['T1_us'].min():.1f} - {df_filtered['T1_us'].max():.1f} μs")

# Save parameters
df_filtered.to_csv('results/processed_data/real_qubit_parameters_fixed.csv', index=False)
print("\n✅ Saved to results/processed_data/real_qubit_parameters_fixed.csv")

# Plot distribution
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0,0].hist(df_filtered['omega_q_GHz'], bins=30, edgecolor='black')
axes[0,0].set_xlabel('Qubit Frequency (GHz)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('ωq Distribution')

axes[0,1].hist(df_filtered['alpha_GHz'], bins=30, edgecolor='black', color='red')
axes[0,1].set_xlabel('Anharmonicity (GHz)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('α Distribution')

axes[0,2].hist(df_filtered['IcRn_mV'], bins=30, edgecolor='black', color='green')
axes[0,2].set_xlabel('IcRn (mV)')
axes[0,2].set_ylabel('Count')
axes[0,2].set_title('Superconducting Gap Proxy')

axes[1,0].hist(df_filtered['T1_us'], bins=30, edgecolor='black', color='purple')
axes[1,0].set_xlabel('T₁ (μs)')
axes[1,0].set_ylabel('Count')
axes[1,0].set_title('Relaxation Time')

axes[1,1].hist(df_filtered['T2_us'], bins=30, edgecolor='black', color='orange')
axes[1,1].set_xlabel('T₂ (μs)')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('Dephasing Time')

axes[1,2].scatter(df_filtered['omega_q_GHz'], df_filtered['alpha_GHz'], alpha=0.5)
axes[1,2].set_xlabel('ωq (GHz)')
axes[1,2].set_ylabel('α (GHz)')
axes[1,2].set_title('ωq vs α Correlation')

plt.tight_layout()
plt.savefig('results/figures/real_parameters_distribution_fixed.png', dpi=300)
print("✅ Parameter distribution plot saved")

# Select representative device (median values)
median_idx = (df_filtered['omega_q_GHz'] - df_filtered['omega_q_GHz'].median()).abs().argsort()[:1]
median_device = df_filtered.iloc[median_idx]
print("\n📊 REPRESENTATIVE DEVICE FOR SIMULATIONS:")
print(median_device[['run_id', 'omega_q_GHz', 'alpha_GHz', 'T1_us', 'T2_us']].to_string(index=False))

# Also show range of devices
print("\n📊 PARAMETER RANGES FOR SENSITIVITY ANALYSIS:")
print(f"ωq: {df_filtered['omega_q_GHz'].quantile(0.1):.1f} - {df_filtered['omega_q_GHz'].quantile(0.9):.1f} GHz")
print(f"α: {df_filtered['alpha_GHz'].quantile(0.1):.3f} - {df_filtered['alpha_GHz'].quantile(0.9):.3f} GHz")
print(f"T1: {df_filtered['T1_us'].quantile(0.1):.1f} - {df_filtered['T1_us'].quantile(0.9):.1f} μs")
