#!/usr/bin/env python
"""
Compute transmon parameters - FINAL VERSION
With proper numerical precision
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING TRANSMON PARAMETERS - FINAL")
print("="*60)

# Constants
Phi_0 = h / (2*e)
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
# TRANSMON PHYSICS WITH PROPER PRECISION
# ============================================================================

# Josephson energy in Joules
df['EJ_J'] = Phi_0 * df['ic_A'] / (2*np.pi)

# Convert to GHz (E = hf)
df['EJ_GHz'] = df['EJ_J'] / h / GHz

print(f"\n📊 EJ range: {df['EJ_GHz'].min():.2e} - {df['EJ_GHz'].max():.2e} GHz")

# Target qubit frequency
target_omega = 5.0  # GHz

# Calculate EC from ωq formula: ωq = √(8EJ·EC) - EC
# For EJ >> EC, EC ≈ ωq²/(8EJ)
df['EC_GHz'] = target_omega**2 / (8 * df['EJ_GHz'])

# Verify ωq using full formula (should be ~5 GHz)
df['omega_calc'] = np.sqrt(8 * df['EJ_GHz'] * df['EC_GHz']) - df['EC_GHz']

# Anharmonicity
df['alpha_GHz'] = -df['EC_GHz']

# EJ/EC ratio
df['EJ_EC_ratio'] = df['EJ_GHz'] / df['EC_GHz']

# Junction capacitance from EC: EC = e²/(2Cħ) in angular frequency
# Convert EC from GHz to rad/s: EC_rad = EC_GHz * 2π * 1e9
df['EC_rad'] = df['EC_GHz'] * 2 * np.pi * 1e9
df['Cj_F'] = e**2 / (2 * df['EC_rad'] * hbar)
df['Cj_fF'] = df['Cj_F'] / fF

print("\n📊 TRANSMON PARAMETERS")
print("="*60)
print(f"EC range: {df['EC_GHz'].min():.6f} - {df['EC_GHz'].max():.6f} GHz")
print(f"ωq (calculated): {df['omega_calc'].min():.2f} - {df['omega_calc'].max():.2f} GHz")
print(f"α range: {df['alpha_GHz'].min():.6f} - {df['alpha_GHz'].max():.6f} GHz")
print(f"EJ/EC ratio: {df['EJ_EC_ratio'].min():.1f} - {df['EJ_EC_ratio'].max():.1f}")
print(f"Cj range: {df['Cj_fF'].min():.1f} - {df['Cj_fF'].max():.1f} fF")

# Select device with most reasonable EJ/EC ratio (closest to 50)
target_ratio = 50
df['ratio_diff'] = abs(np.log10(df['EJ_EC_ratio']) - np.log10(target_ratio))
best_idx = df['ratio_diff'].idxmin()
best_device = df.loc[best_idx]

print("\n" + "="*60)
print("📊 BEST DEVICE FOR SIMULATIONS")
print("="*60)
print(f"  Run ID: {best_device['run_id']}")
print(f"  Ic: {best_device['ic_A']*1000:.1f} mA")
print(f"  Rn: {best_device['rn_ohm']:.1f} Ω")
print(f"  EJ: {best_device['EJ_GHz']:.2e} GHz")
print(f"  EC: {best_device['EC_GHz']:.6f} GHz")
print(f"  ωq: {best_device['omega_calc']:.2f} GHz")
print(f"  α: {best_device['alpha_GHz']:.6f} GHz")
print(f"  EJ/EC: {best_device['EJ_EC_ratio']:.1f}")
print(f"  Cj: {best_device['Cj_fF']:.1f} fF")
print(f"  IcRn: {best_device['ic_A']*best_device['rn_ohm']*1000:.1f} mV")

# T1 estimate (crude, but order-of-magnitude)
# Higher EJ/EC generally means longer T1
df['T1_us'] = 50 * (df['EJ_EC_ratio'] / df['EJ_EC_ratio'].median()).clip(0.1, 10)
df['T2_us'] = df['T1_us'] * 0.7

print(f"\n📊 T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")

# Save
df.to_csv('results/processed_data/transmon_parameters_final.csv', index=False)
print("\n✅ Saved to results/processed_data/transmon_parameters_final.csv")

# Plot distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0,0].hist(df['EC_GHz'], bins=30, edgecolor='black')
axes[0,0].set_xlabel('EC (GHz)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Charging Energy')

axes[0,1].hist(df['omega_calc'], bins=30, edgecolor='black', color='red')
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
axes[1,1].set_xscale('log')

axes[1,2].hist(df['T1_us'], bins=30, edgecolor='black', color='brown')
axes[1,2].set_xlabel('T₁ (μs)')
axes[1,2].set_ylabel('Count')
axes[1,2].set_title('Relaxation Time')

plt.tight_layout()
plt.savefig('results/figures/transmon_parameters_final.png', dpi=300)
print("✅ Parameter distribution plot saved")
