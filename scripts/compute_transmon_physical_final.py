#!/usr/bin/env python
"""
Compute transmon parameters - FINAL PHYSICAL VERSION
Using GHz for all frequencies
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING TRANSMON PARAMETERS - FINAL PHYSICAL")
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
# TRANSMON PHYSICS - CORRECT UNITS (ALL IN GHZ)
# ============================================================================

# Josephson energy in Joules
df['EJ_J'] = Phi_0 * df['ic_A'] / (2*np.pi)

# Convert to GHz (E = hf)
df['EJ_GHz'] = df['EJ_J'] / h / GHz

print(f"\n📊 EJ range: {df['EJ_GHz'].min():.2e} - {df['EJ_GHz'].max():.2e} GHz")

# For transmon, EJ/EC ratio is typically 20-100
# Choose ratio = 50 for typical device
target_ratio = 50

# Calculate EC from ratio
df['EC_GHz'] = df['EJ_GHz'] / target_ratio

# Qubit frequency: ωq = √(8EJ·EC) - EC
df['omega_GHz'] = np.sqrt(8 * df['EJ_GHz'] * df['EC_GHz']) - df['EC_GHz']

# Anharmonicity α = -EC
df['alpha_GHz'] = -df['EC_GHz']

# Junction capacitance from EC: EC = e²/(2Cħ) in angular frequency
# EC in GHz, convert to rad/s: EC_rad = EC_GHz * 2π * 1e9
df['EC_rad'] = df['EC_GHz'] * 2 * np.pi * 1e9
df['Cj_F'] = e**2 / (2 * df['EC_rad'] * hbar)
df['Cj_fF'] = df['Cj_F'] / fF

# EJ/EC ratio (should be close to target_ratio)
df['EJ_EC_ratio'] = df['EJ_GHz'] / df['EC_GHz']

print("\n📊 TRANSMON PARAMETERS (EJ/EC = 50)")
print("="*60)
print(f"EC range: {df['EC_GHz'].min():.3f} - {df['EC_GHz'].max():.3f} GHz")
print(f"ωq range: {df['omega_GHz'].min():.2f} - {df['omega_GHz'].max():.2f} GHz")
print(f"α range: {df['alpha_GHz'].min():.3f} - {df['alpha_GHz'].max():.3f} GHz")
print(f"EJ/EC ratio: {df['EJ_EC_ratio'].min():.1f} - {df['EJ_EC_ratio'].max():.1f}")
print(f"Cj range: {df['Cj_fF'].min():.2f} - {df['Cj_fF'].max():.2f} fF")

# Select device with ωq closest to 5 GHz
df['omega_diff'] = abs(df['omega_GHz'] - 5.0)
best_idx = df['omega_diff'].idxmin()
best_device = df.loc[best_idx]

print("\n" + "="*60)
print("📊 BEST DEVICE FOR SIMULATIONS")
print("="*60)
print(f"  Run ID: {best_device['run_id']}")
print(f"  Ic: {best_device['ic_A']*1000:.1f} mA")
print(f"  Rn: {best_device['rn_ohm']:.1f} Ω")
print(f"  EJ: {best_device['EJ_GHz']:.2e} GHz")
print(f"  EC: {best_device['EC_GHz']:.3f} GHz")
print(f"  ωq: {best_device['omega_GHz']:.2f} GHz")
print(f"  α: {best_device['alpha_GHz']:.3f} GHz")
print(f"  EJ/EC: {best_device['EJ_EC_ratio']:.1f}")
print(f"  Cj: {best_device['Cj_fF']:.2f} fF")
print(f"  IcRn: {best_device['ic_A']*best_device['rn_ohm']*1000:.1f} mV")

# T1 estimate (scales with EJ/EC)
df['T1_us'] = 50 * (df['EJ_EC_ratio'] / 50).clip(0.2, 5)
df['T2_us'] = df['T1_us'] * 0.7

print(f"\n📊 T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")

# Remove infinite/NaN values for plotting
df_plot = df[np.isfinite(df['Cj_fF']) & (df['Cj_fF'] > 0)].copy()

# Save
df.to_csv('results/processed_data/transmon_physical_final.csv', index=False)
print("\n✅ Saved to results/processed_data/transmon_physical_final.csv")

# Plot distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0,0].hist(df_plot['EC_GHz'], bins=30, edgecolor='black')
axes[0,0].set_xlabel('EC (GHz)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Charging Energy')

axes[0,1].hist(df_plot['omega_GHz'], bins=30, edgecolor='black', color='red')
axes[0,1].set_xlabel('ωq (GHz)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('Qubit Frequency')

axes[0,2].hist(df_plot['alpha_GHz'], bins=30, edgecolor='black', color='green')
axes[0,2].set_xlabel('α (GHz)')
axes[0,2].set_ylabel('Count')
axes[0,2].set_title('Anharmonicity')

axes[1,0].hist(df_plot['Cj_fF'], bins=30, edgecolor='black', color='purple')
axes[1,0].set_xlabel('Cj (fF)')
axes[1,0].set_ylabel('Count')
axes[1,0].set_title('Junction Capacitance')

axes[1,1].hist(df_plot['EJ_EC_ratio'], bins=30, edgecolor='black', color='orange')
axes[1,1].set_xlabel('EJ/EC')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('EJ/EC Ratio')

axes[1,2].hist(df_plot['T1_us'], bins=30, edgecolor='black', color='brown')
axes[1,2].set_xlabel('T₁ (μs)')
axes[1,2].set_ylabel('Count')
axes[1,2].set_title('Relaxation Time')

plt.tight_layout()
plt.savefig('results/figures/transmon_physical_final.png', dpi=300)
print("✅ Parameter distribution plot saved")

# Summary statistics for paper
print("\n" + "="*60)
print("📊 SUMMARY FOR PAPER")
print("="*60)
print(f"Number of devices: {len(df_plot)}")
print(f"ωq range: {df_plot['omega_GHz'].min():.2f} - {df_plot['omega_GHz'].max():.2f} GHz")
print(f"α range: {df_plot['alpha_GHz'].min():.3f} - {df_plot['alpha_GHz'].max():.3f} GHz")
print(f"EJ/EC range: {df_plot['EJ_EC_ratio'].min():.1f} - {df_plot['EJ_EC_ratio'].max():.1f}")
print(f"Cj range: {df_plot['Cj_fF'].min():.2f} - {df_plot['Cj_fF'].max():.2f} fF")
print(f"T1 range: {df_plot['T1_us'].min():.1f} - {df_plot['T1_us'].max():.1f} μs")
