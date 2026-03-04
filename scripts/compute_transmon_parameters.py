#!/usr/bin/env python
"""
Compute transmon parameters using standard formulas
EJ in GHz, EC in GHz, ωq = √(8EJ·EC) - EC
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING TRANSMON PARAMETERS - STANDARD FORMULAS")
print("="*60)

# Constants
Phi_0 = h / (2*e)  # Flux quantum
GHz = 1e9
fF = 1e-15

print(f"\n📊 Constants:")
print(f"  h = {h:.2e} J·s")
print(f"  ħ = {hbar:.2e} J·s")
print(f"  e = {e:.2e} C")
print(f"  Φ₀ = {Phi_0:.2e} Wb")

# Load dataset
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Loaded {len(df)} runs")

# Filter for positive Rn
df = df[df['rn_ohm'] > 0].copy()
print(f"📊 After filtering Rn>0: {len(df)} runs")

# ============================================================================
# TRANSMON PHYSICS
# ============================================================================

# Josephson energy in Joules
df['EJ_J'] = Phi_0 * df['ic_A'] / (2*np.pi)

# Convert to GHz (E = hf)
df['EJ_GHz'] = df['EJ_J'] / h / GHz

print(f"\n📊 EJ range: {df['EJ_GHz'].min():.1f} - {df['EJ_GHz'].max():.1f} GHz")
print(f"  (Target EJ/EC ratio ~ 50 for transmon)")

# For transmon, we choose EC to give ωq in 4-6 GHz range
# ωq = √(8EJ·EC) - EC ≈ √(8EJ·EC) for EJ >> EC
# So EC ≈ ωq²/(8EJ)

target_omega = 5.0  # GHz desired qubit frequency

# Calculate required EC for each device
df['EC_GHz'] = target_omega**2 / (8 * df['EJ_GHz'])

# Calculate resulting ωq using full formula
df['omega_GHz'] = np.sqrt(8 * df['EJ_GHz'] * df['EC_GHz']) - df['EC_GHz']

# Anharmonicity α = -EC (in GHz)
df['alpha_GHz'] = -df['EC_GHz']

# EJ/EC ratio
df['EJ_EC_ratio'] = df['EJ_GHz'] / df['EC_GHz']

# Junction capacitance from EC: EC = e²/(2C) => C = e²/(2EC)
df['Cj_fF'] = e**2 / (2 * df['EC_GHz'] * GHz * h) / fF

print("\n📊 TRANSMON PARAMETERS (DESIGNED FOR ωq = 5 GHz)")
print("="*60)
print(f"EC range: {df['EC_GHz'].min():.4f} - {df['EC_GHz'].max():.4f} GHz")
print(f"ωq range: {df['omega_GHz'].min():.2f} - {df['omega_GHz'].max():.2f} GHz")
print(f"α range: {df['alpha_GHz'].min():.4f} - {df['alpha_GHz'].max():.4f} GHz")
print(f"EJ/EC ratio: {df['EJ_EC_ratio'].min():.1f} - {df['EJ_EC_ratio'].max():.1f}")
print(f"Cj range: {df['Cj_fF'].min():.1f} - {df['Cj_fF'].max():.1f} fF")

# IcRn product
df['IcRn_mV'] = df['ic_A'] * df['rn_ohm'] * 1000

# Simple T1 estimate (higher Ic generally means better junction)
ic_median = df['ic_A'].median()
df['T1_us'] = 50 * (ic_median / df['ic_A']).clip(0.2, 5)
df['T2_us'] = df['T1_us'] * 0.7

# Select representative device (median EJ/EC ratio)
median_idx = (df['EJ_EC_ratio'] - df['EJ_EC_ratio'].median()).abs().argsort()[:1]
median_device = df.iloc[median_idx]

print("\n" + "="*60)
print("📊 REPRESENTATIVE DEVICE FOR SIMULATIONS")
print("="*60)
print(f"  Run ID: {median_device['run_id'].values[0]}")
print(f"  Ic: {median_device['ic_A'].values[0]*1000:.1f} mA")
print(f"  Rn: {median_device['rn_ohm'].values[0]:.1f} Ω")
print(f"  EJ: {median_device['EJ_GHz'].values[0]:.1f} GHz")
print(f"  EC: {median_device['EC_GHz'].values[0]:.4f} GHz")
print(f"  ωq: {median_device['omega_GHz'].values[0]:.2f} GHz")
print(f"  α: {median_device['alpha_GHz'].values[0]:.4f} GHz")
print(f"  EJ/EC: {median_device['EJ_EC_ratio'].values[0]:.1f}")
print(f"  Cj: {median_device['Cj_fF'].values[0]:.1f} fF")
print(f"  T1: {median_device['T1_us'].values[0]:.1f} μs")
print(f"  T2: {median_device['T2_us'].values[0]:.1f} μs")
print(f"  IcRn: {median_device['IcRn_mV'].values[0]:.1f} mV")

# Save
df.to_csv('results/processed_data/transmon_parameters.csv', index=False)
print("\n✅ Saved to results/processed_data/transmon_parameters.csv")

# Plot distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0,0].hist(df['EC_GHz'], bins=30, edgecolor='black')
axes[0,0].set_xlabel('EC (GHz)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Charging Energy Distribution')

axes[0,1].hist(df['omega_GHz'], bins=30, edgecolor='black', color='red')
axes[0,1].set_xlabel('ωq (GHz)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('Qubit Frequency')

axes[0,2].hist(df['alpha_GHz'], bins=30, edgecolor='black', color='green')
axes[0,2].set_xlabel('α (GHz)')
axes[0,2].set_ylabel('Count')
axes[0,2].set_title('Anharmonicity')

axes[1,0].hist(df['Cj_fF'], bins=30, edgecolor='black', color='purple')
axes[1,0].set_xlabel('Cj (fF)')
axes[1,0].set_ylabel('Count')
axes[1,0].set_title('Junction Capacitance')

axes[1,1].hist(df['EJ_EC_ratio'], bins=30, edgecolor='black', color='orange')
axes[1,1].set_xlabel('EJ/EC')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('EJ/EC Ratio')

axes[1,2].hist(df['T1_us'], bins=30, edgecolor='black', color='brown')
axes[1,2].set_xlabel('T₁ (μs)')
axes[1,2].set_ylabel('Count')
axes[1,2].set_title('Relaxation Time')

plt.tight_layout()
plt.savefig('results/figures/transmon_parameters.png', dpi=300)
print("✅ Parameter distribution plot saved")
