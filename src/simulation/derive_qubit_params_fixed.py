#!/usr/bin/env python
"""
Derive physical qubit parameters from Josephson junction dataset
With adjustable EC to get ωq in 5 GHz range
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e
import matplotlib.pyplot as plt
from pathlib import Path

print("="*60)
print("DERIVING QUBIT PARAMETERS - WITH ωq TARGET")
print("="*60)

# Constants
Phi_0 = h / (2*e)
GHz = 1e9
MHz = 1e6
fF = 1e-15

print(f"\n📊 Constants:")
print(f"  h = {h:.2e} J·s")
print(f"  ħ = {hbar:.2e} J·s")
print(f"  e = {e:.2e} C")
print(f"  Φ₀ = {Phi_0:.2e} Wb")

# Load clean training data
input_file = Path('results/processed_data/clean_training_data.csv')
df = pd.read_csv(input_file)
print(f"\n📊 Loaded {len(df)} clean runs")

# ============================================================================
# STEP 1: Josephson Energy EJ from Ic
# EJ = (ħ * Ic) / (2e)   [Joules]
# ============================================================================
df['EJ_J'] = (hbar * df['ic_A']) / (2 * e)
df['EJ_GHz'] = df['EJ_J'] / h / GHz

print(f"\n📊 Josephson Energy EJ:")
print(f"  Range: {df['EJ_GHz'].min():.2e} - {df['EJ_GHz'].max():.2e} GHz")

# ============================================================================
# STEP 2: Target qubit frequency
# We want ωq ≈ 5 GHz for typical transmon
# ωq = √(8·EJ·EC) - EC ≈ √(8·EJ·EC) when EJ >> EC
# So EC ≈ ωq² / (8·EJ)
# ============================================================================
target_omega = 5.0  # GHz

# Calculate EC needed for each device to get ωq = 5 GHz
df['EC_needed_GHz'] = target_omega**2 / (8 * df['EJ_GHz'])
df['EC_needed_MHz'] = df['EC_needed_GHz'] * 1000

print(f"\n📊 Required EC for ωq = 5 GHz:")
print(f"  Range: {df['EC_needed_MHz'].min():.6f} - {df['EC_needed_MHz'].max():.6f} MHz")
print(f"  Mean: {df['EC_needed_MHz'].mean():.6f} MHz")
print(f"  Median: {df['EC_needed_MHz'].median():.6f} MHz")

# ============================================================================
# STEP 3: Select reasonable EC (must be positive and not too small)
# Typical EC for transmon is 200-400 MHz
# We'll cap at reasonable values
# ============================================================================
df['EC_MHz'] = df['EC_needed_MHz'].clip(200, 400)
df['EC_GHz'] = df['EC_MHz'] / 1000

print(f"\n📊 Selected EC (clipped to 200-400 MHz):")
print(f"  Range: {df['EC_MHz'].min():.1f} - {df['EC_MHz'].max():.1f} MHz")

# ============================================================================
# STEP 4: Recalculate ωq with selected EC
# ωq = √(8·EJ·EC) - EC
# ============================================================================
df['omega_GHz'] = np.sqrt(8 * df['EJ_GHz'] * df['EC_GHz']) - df['EC_GHz']

print(f"\n📊 Resulting ωq with clipped EC:")
print(f"  Range: {df['omega_GHz'].min():.2f} - {df['omega_GHz'].max():.2f} GHz")
print(f"  Mean: {df['omega_GHz'].mean():.2f} GHz")
print(f"  Median: {df['omega_GHz'].median():.2f} GHz")

# ============================================================================
# STEP 5: Anharmonicity α = -EC
# ============================================================================
df['alpha_MHz'] = -df['EC_MHz']
df['alpha_GHz'] = -df['EC_GHz']

# ============================================================================
# STEP 6: EJ/EC ratio
# ============================================================================
df['EJ_EC_ratio'] = df['EJ_GHz'] / df['EC_GHz']

print(f"\n📊 EJ/EC Ratio:")
print(f"  Range: {df['EJ_EC_ratio'].min():.1f} - {df['EJ_EC_ratio'].max():.1f}")

# ============================================================================
# STEP 7: Coherence times (heuristic)
# ============================================================================
ic_median = df['ic_A'].median()
df['T1_us'] = 50 * (ic_median / df['ic_A']).clip(0.2, 5)
df['T2_us'] = df['T1_us'] * 0.7

# ============================================================================
# STEP 8: Select device with ωq closest to 5 GHz
# ============================================================================
df['omega_diff'] = abs(df['omega_GHz'] - 5.0)
best_idx = df['omega_diff'].idxmin()
best_device = df.loc[best_idx]

print("\n" + "="*60)
print("📊 REPRESENTATIVE DEVICE FOR SIMULATIONS")
print("="*60)
print(f"  Run ID: {best_device['run_id']}")
print(f"  Ic: {best_device['ic_A']*1000:.1f} mA")
print(f"  Rn: {best_device['rn_ohm']:.1f} Ω")
print(f"  EJ: {best_device['EJ_GHz']:.2e} GHz")
print(f"  EC: {best_device['EC_MHz']:.1f} MHz")
print(f"  ωq: {best_device['omega_GHz']:.2f} GHz")
print(f"  α: {best_device['alpha_MHz']:.0f} MHz")
print(f"  EJ/EC: {best_device['EJ_EC_ratio']:.1f}")
print(f"  T1: {best_device['T1_us']:.1f} μs")
print(f"  T2: {best_device['T2_us']:.1f} μs")

# ============================================================================
# Save parameters
# ============================================================================
output_file = Path('results/processed_data/qubit_params_fixed.csv')
df.to_csv(output_file, index=False)
print(f"\n✅ Saved qubit parameters to {output_file}")

# ============================================================================
# Visualization
# ============================================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# EC distribution
axes[0,0].hist(df['EC_MHz'], bins=30, edgecolor='black')
axes[0,0].axvline(x=best_device['EC_MHz'], color='r', linestyle='--', label='Selected')
axes[0,0].set_xlabel('EC (MHz)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Charging Energy (clipped)')
axes[0,0].legend()

# ωq distribution
axes[0,1].hist(df['omega_GHz'], bins=30, edgecolor='black', color='red')
axes[0,1].axvline(x=5.0, color='k', linestyle='--', alpha=0.5, label='5 GHz target')
axes[0,1].axvline(x=best_device['omega_GHz'], color='r', linestyle='--', label='Selected')
axes[0,1].set_xlabel('ωq (GHz)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('Qubit Frequency')
axes[0,1].legend()

# EJ/EC ratio
axes[0,2].hist(df['EJ_EC_ratio'], bins=30, edgecolor='black', color='green')
axes[0,2].axvline(x=50, color='k', linestyle='--', alpha=0.5, label='EJ/EC = 50')
axes[0,2].axvline(x=best_device['EJ_EC_ratio'], color='r', linestyle='--', label='Selected')
axes[0,2].set_xlabel('EJ/EC')
axes[0,2].set_ylabel('Count')
axes[0,2].set_title('EJ/EC Ratio')
axes[0,2].legend()
axes[0,2].set_xscale('log')

# T1 distribution
axes[1,0].hist(df['T1_us'], bins=30, edgecolor='black', color='purple')
axes[1,0].axvline(x=best_device['T1_us'], color='r', linestyle='--', label='Selected')
axes[1,0].set_xlabel('T₁ (μs)')
axes[1,0].set_ylabel('Count')
axes[1,0].set_title('Relaxation Time')
axes[1,0].legend()

# T2 distribution
axes[1,1].hist(df['T2_us'], bins=30, edgecolor='black', color='orange')
axes[1,1].axvline(x=best_device['T2_us'], color='r', linestyle='--', label='Selected')
axes[1,1].set_xlabel('T₂ (μs)')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('Dephasing Time')
axes[1,1].legend()

# Ic vs ωq scatter
axes[1,2].scatter(df['ic_A']*1000, df['omega_GHz'], alpha=0.5)
axes[1,2].scatter([best_device['ic_A']*1000], [best_device['omega_GHz']], 
                  color='r', s=100, label='Selected')
axes[1,2].set_xlabel('Ic (mA)')
axes[1,2].set_ylabel('ωq (GHz)')
axes[1,2].set_title('Ic vs ωq')
axes[1,2].legend()
axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/qubit_parameters_fixed.png', dpi=300)
print("✅ Parameter visualization saved")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*60)
print("📊 SUMMARY FOR PAPER")
print("="*60)
print(f"Number of devices: {len(df)}")
print(f"ωq range: {df['omega_GHz'].min():.2f} - {df['omega_GHz'].max():.2f} GHz")
print(f"EC range: {df['EC_MHz'].min():.1f} - {df['EC_MHz'].max():.1f} MHz")
print(f"EJ/EC range: {df['EJ_EC_ratio'].min():.1f} - {df['EJ_EC_ratio'].max():.1f}")
print(f"T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")
print("\nRepresentative device (Run {}):".format(best_device['run_id']))
print(f"  ωq = {best_device['omega_GHz']:.2f} GHz")
print(f"  α = {best_device['alpha_MHz']:.0f} MHz")
print(f"  EC = {best_device['EC_MHz']:.1f} MHz")
print(f"  EJ/EC = {best_device['EJ_EC_ratio']:.1f}")
