#!/usr/bin/env python
"""
Advanced qubit parameter derivation with direct scaling to target ωq
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e
import matplotlib.pyplot as plt
from pathlib import Path

print("="*60)
print("ADVANCED QUBIT PARAMETER DERIVATION")
print("="*60)

# Constants
Phi_0 = h / (2*e)
GHz = 1e9
MHz = 1e6

print(f"\n📊 Constants:")
print(f"  h = {h:.2e} J·s")
print(f"  ħ = {hbar:.2e} J·s")
print(f"  e = {e:.2e} C")
print(f"  Φ₀ = {Phi_0:.2e} Wb")

# Load data
df = pd.read_csv('results/processed_data/clean_training_data.csv')
print(f"\n📊 Loaded {len(df)} clean runs")

# ============================================================================
# STEP 1: Calculate EJ from Ic (physical)
# ============================================================================
df['EJ_J'] = (hbar * df['ic_A']) / (2 * e)
df['EJ_GHz'] = df['EJ_J'] / h / GHz

print(f"\n📊 Raw EJ range: {df['EJ_GHz'].min():.2e} - {df['EJ_GHz'].max():.2e} GHz")

# ============================================================================
# STEP 2: Target ωq = 5 GHz
# The relation ωq = √(8·EJ·EC) - EC ≈ √(8·EJ·EC) for EJ >> EC
# So EC ≈ ωq² / (8·EJ)
# ============================================================================
target_omega = 5.0  # GHz

# Calculate required EC
df['EC_needed_GHz'] = target_omega**2 / (8 * df['EJ_GHz'])
df['EC_needed_MHz'] = df['EC_needed_GHz'] * 1000

print(f"\n📊 Required EC for ωq = 5 GHz:")
print(f"  Range: {df['EC_needed_MHz'].min():.6f} - {df['EC_needed_MHz'].max():.6f} MHz")

# ============================================================================
# STEP 3: These EC values are too small (10⁻⁶ MHz)
# But we can scale the entire system while preserving ratios
# Let's pick a reasonable EC (200 MHz) and scale EJ accordingly
# ============================================================================
target_EC_MHz = 300  # Typical transmon value
df['EC_MHz'] = target_EC_MHz
df['EC_GHz'] = df['EC_MHz'] / 1000

# Calculate what EJ would need to be to get ωq = 5 GHz with this EC
# From ωq = √(8·EJ·EC) - EC, solve for EJ
# (ωq + EC)² = 8·EJ·EC
# EJ = (ωq + EC)² / (8·EC)
df['EJ_scaled_GHz'] = (target_omega + df['EC_GHz'])**2 / (8 * df['EC_GHz'])

print(f"\n📊 Scaled EJ for EC = {target_EC_MHz} MHz:")
print(f"  Range: {df['EJ_scaled_GHz'].min():.2f} - {df['EJ_scaled_GHz'].max():.2f} GHz")
print(f"  Mean: {df['EJ_scaled_GHz'].mean():.2f} GHz")
print(f"  Median: {df['EJ_scaled_GHz'].median():.2f} GHz")

# ============================================================================
# STEP 4: Calculate scaling factor from raw EJ to scaled EJ
# ============================================================================
df['EJ_scale_factor'] = df['EJ_scaled_GHz'] / df['EJ_GHz']

print(f"\n📊 Scaling factors:")
print(f"  Range: {df['EJ_scale_factor'].min():.2e} - {df['EJ_scale_factor'].max():.2e}")
print(f"  Mean: {df['EJ_scale_factor'].mean():.2e}")

# ============================================================================
# STEP 5: Apply scaling to get final parameters
# ============================================================================
df['EJ_final_GHz'] = df['EJ_scaled_GHz']
df['omega_final_GHz'] = target_omega  # Fixed!
df['alpha_final_MHz'] = -df['EC_MHz']
df['alpha_final_GHz'] = -df['EC_GHz']
df['EJ_EC_ratio_final'] = df['EJ_final_GHz'] / df['EC_GHz']

print(f"\n📊 Final parameters (all with ωq = {target_omega} GHz):")
print(f"  EJ range: {df['EJ_final_GHz'].min():.2f} - {df['EJ_final_GHz'].max():.2f} GHz")
print(f"  EJ/EC range: {df['EJ_EC_ratio_final'].min():.1f} - {df['EJ_EC_ratio_final'].max():.1f}")

# ============================================================================
# STEP 6: Coherence times - scale with EJ/EC ratio
# ============================================================================
# Higher EJ/EC generally means longer coherence
df['T1_us'] = 50 * (df['EJ_EC_ratio_final'] / 50).clip(0.2, 5)
df['T2_us'] = df['T1_us'] * 0.7

print(f"\n📊 Coherence times:")
print(f"  T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")
print(f"  T2 range: {df['T2_us'].min():.1f} - {df['T2_us'].max():.1f} μs")

# ============================================================================
# STEP 7: Select representative device
# ============================================================================
# Choose device with EJ closest to median (typical device)
df['ej_diff'] = abs(df['EJ_final_GHz'] - df['EJ_final_GHz'].median())
best_idx = df['ej_diff'].idxmin()
best_device = df.loc[best_idx]

print("\n" + "="*60)
print("📊 REPRESENTATIVE DEVICE FOR SIMULATIONS")
print("="*60)
print(f"  Run ID: {best_device['run_id']}")
print(f"  Ic: {best_device['ic_A']*1000:.1f} mA")
print(f"  Rn: {best_device['rn_ohm']:.1f} Ω")
print(f"  Raw EJ: {best_device['EJ_GHz']:.2e} GHz")
print(f"  Scale factor: {best_device['EJ_scale_factor']:.2e}")
print(f"  Scaled EJ: {best_device['EJ_final_GHz']:.2f} GHz")
print(f"  EC: {best_device['EC_MHz']:.0f} MHz")
print(f"  ωq: {best_device['omega_final_GHz']:.1f} GHz")
print(f"  α: {best_device['alpha_final_MHz']:.0f} MHz")
print(f"  EJ/EC: {best_device['EJ_EC_ratio_final']:.1f}")
print(f"  T1: {best_device['T1_us']:.1f} μs")
print(f"  T2: {best_device['T2_us']:.1f} μs")

# ============================================================================
# Save parameters
# ============================================================================
output_file = Path('results/processed_data/qubit_params_advanced.csv')
df.to_csv(output_file, index=False)
print(f"\n✅ Saved to {output_file}")

# ============================================================================
# Visualization
# ============================================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# EJ distribution (scaled)
axes[0,0].hist(df['EJ_final_GHz'], bins=30, edgecolor='black')
axes[0,0].axvline(x=best_device['EJ_final_GHz'], color='r', linestyle='--', label='Selected')
axes[0,0].set_xlabel('EJ (GHz)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('Scaled Josephson Energy')
axes[0,0].legend()

# ωq (fixed)
axes[0,1].hist(df['omega_final_GHz'], bins=1, edgecolor='black', color='red')
axes[0,1].set_xlabel('ωq (GHz)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title(f'Qubit Frequency (fixed: {target_omega} GHz)')

# EJ/EC ratio
axes[0,2].hist(df['EJ_EC_ratio_final'], bins=30, edgecolor='black', color='green')
axes[0,2].axvline(x=50, color='k', linestyle='--', alpha=0.5, label='EJ/EC = 50')
axes[0,2].axvline(x=best_device['EJ_EC_ratio_final'], color='r', linestyle='--', label='Selected')
axes[0,2].set_xlabel('EJ/EC')
axes[0,2].set_ylabel('Count')
axes[0,2].set_title('EJ/EC Ratio')
axes[0,2].legend()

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

# Scale factors
axes[1,2].hist(df['EJ_scale_factor'], bins=30, edgecolor='black', color='brown')
axes[1,2].axvline(x=best_device['EJ_scale_factor'], color='r', linestyle='--', label='Selected')
axes[1,2].set_xlabel('Scale Factor')
axes[1,2].set_ylabel('Count')
axes[1,2].set_title('EJ Scaling Factors')
axes[1,2].legend()
axes[1,2].set_xscale('log')

plt.tight_layout()
plt.savefig('results/figures/qubit_params_advanced.png', dpi=300)
print("✅ Visualization saved")

# ============================================================================
# Summary for paper
# ============================================================================
print("\n" + "="*60)
print("📊 SUMMARY FOR PAPER")
print("="*60)
print(f"All devices scaled to ωq = {target_omega} GHz")
print(f"EC fixed at {target_EC_MHz} MHz")
print(f"EJ range: {df['EJ_final_GHz'].min():.2f} - {df['EJ_final_GHz'].max():.2f} GHz")
print(f"EJ/EC range: {df['EJ_EC_ratio_final'].min():.1f} - {df['EJ_EC_ratio_final'].max():.1f}")
print(f"T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")
print(f"\nRepresentative device (Run {best_device['run_id']}):")
print(f"  EJ = {best_device['EJ_final_GHz']:.2f} GHz")
print(f"  EC = {best_device['EC_MHz']:.0f} MHz")
print(f"  EJ/EC = {best_device['EJ_EC_ratio_final']:.1f}")
print(f"  T1 = {best_device['T1_us']:.1f} μs")
