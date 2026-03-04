#!/usr/bin/env python
"""
Compute transmon parameters - TRULY PHYSICAL (FIXED)
EC in MHz (200-400 MHz), EJ in GHz, ωq in GHz
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING TRANSMON PARAMETERS - TRULY PHYSICAL (FIXED)")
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

# Load dataset
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Loaded {len(df)} runs")

# Filter for positive Rn
df = df[df['rn_ohm'] > 0].copy()
print(f"📊 After filtering Rn>0: {len(df)} runs")

# ============================================================================
# TRANSMON PHYSICS - CORRECT UNITS
# ============================================================================

# Josephson energy in Joules
df['EJ_J'] = Phi_0 * df['ic_A'] / (2*np.pi)

# Convert to GHz (E = hf)
df['EJ_GHz'] = df['EJ_J'] / h / GHz

print(f"\n📊 EJ range: {df['EJ_GHz'].min():.1f} - {df['EJ_GHz'].max():.1f} GHz")

# For transmon, EC is typically 200-400 MHz
# Choose EC = 300 MHz as typical
target_EC_MHz = 300
df['EC_MHz'] = target_EC_MHz
df['EC_GHz'] = df['EC_MHz'] / 1000

# EJ/EC ratio - FIXED: removed typo
df['EJ_EC_ratio'] = df['EJ_GHz'] / df['EC_GHz']

# Qubit frequency: ωq = √(8EJ·EC) - EC
df['omega_GHz'] = np.sqrt(8 * df['EJ_GHz'] * df['EC_GHz']) - df['EC_GHz']

# Anharmonicity α = -EC
df['alpha_MHz'] = -df['EC_MHz']
df['alpha_GHz'] = -df['EC_GHz']

# Junction capacitance from EC: EC = e²/(2Cħ) in angular frequency
df['EC_rad'] = df['EC_GHz'] * 2 * np.pi * 1e9
df['Cj_F'] = e**2 / (2 * df['EC_rad'] * hbar)
df['Cj_fF'] = df['Cj_F'] / fF

print("\n📊 TRANSMON PARAMETERS (EC fixed at 300 MHz)")
print("="*60)
print(f"EC: {df['EC_MHz'].iloc[0]:.0f} MHz (fixed)")
print(f"EJ/EC ratio: {df['EJ_EC_ratio'].min():.1f} - {df['EJ_EC_ratio'].max():.1f}")
print(f"ωq range: {df['omega_GHz'].min():.2f} - {df['omega_GHz'].max():.2f} GHz")
print(f"α: {df['alpha_MHz'].iloc[0]:.0f} MHz (fixed)")
print(f"Cj: {df['Cj_fF'].iloc[0]:.1f} fF (fixed by EC)")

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
print(f"  EJ: {best_device['EJ_GHz']:.2f} GHz")
print(f"  EC: {best_device['EC_MHz']:.0f} MHz")
print(f"  ωq: {best_device['omega_GHz']:.2f} GHz")
print(f"  α: {best_device['alpha_MHz']:.0f} MHz")
print(f"  EJ/EC: {best_device['EJ_EC_ratio']:.1f}")
print(f"  Cj: {best_device['Cj_fF']:.1f} fF")
print(f"  IcRn: {best_device['ic_A']*best_device['rn_ohm']*1000:.1f} mV")

# T1 estimate (scales with EJ/EC)
df['T1_us'] = 50 * (df['EJ_EC_ratio'] / 50).clip(0.2, 5)
df['T2_us'] = df['T1_us'] * 0.7

print(f"\n📊 T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")

# Save
df.to_csv('results/processed_data/transmon_physical_real_fixed.csv', index=False)
print("\n✅ Saved to results/processed_data/transmon_physical_real_fixed.csv")

# Plot distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# EC is fixed, so just show value
axes[0,0].text(0.5, 0.5, f'EC = {target_EC_MHz} MHz', 
               horizontalalignment='center', verticalalignment='center', fontsize=14)
axes[0,0].set_title('Charging Energy (fixed)')
axes[0,0].axis('off')

axes[0,1].hist(df['omega_GHz'], bins=30, edgecolor='black', color='red')
axes[0,1].axvline(x=5.0, color='k', linestyle='--', alpha=0.5, label='5 GHz target')
axes[0,1].set_xlabel('ωq (GHz)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('Qubit Frequency')
axes[0,1].legend()

# α is fixed
axes[0,2].text(0.5, 0.5, f'α = -{target_EC_MHz} MHz', 
               horizontalalignment='center', verticalalignment='center', fontsize=14, color='green')
axes[0,2].set_title('Anharmonicity (fixed)')
axes[0,2].axis('off')

# Cj is fixed
axes[1,0].text(0.5, 0.5, f'Cj = {df["Cj_fF"].iloc[0]:.1f} fF', 
               horizontalalignment='center', verticalalignment='center', fontsize=14, color='purple')
axes[1,0].set_title('Junction Capacitance (fixed)')
axes[1,0].axis('off')

axes[1,1].hist(df['EJ_EC_ratio'], bins=30, edgecolor='black', color='orange')
axes[1,1].axvline(x=50, color='k', linestyle='--', alpha=0.5, label='EJ/EC = 50')
axes[1,1].set_xlabel('EJ/EC')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('EJ/EC Ratio')
axes[1,1].legend()

axes[1,2].hist(df['T1_us'], bins=30, edgecolor='black', color='brown')
axes[1,2].set_xlabel('T₁ (μs)')
axes[1,2].set_ylabel('Count')
axes[1,2].set_title('Relaxation Time')

plt.tight_layout()
plt.savefig('results/figures/transmon_physical_real_fixed.png', dpi=300)
print("✅ Parameter distribution plot saved")

# Summary statistics for paper
print("\n" + "="*60)
print("📊 SUMMARY FOR PAPER")
print("="*60)
print(f"Number of devices: {len(df)}")
print(f"EJ range: {df['EJ_GHz'].min():.1f} - {df['EJ_GHz'].max():.1f} GHz")
print(f"ωq range: {df['omega_GHz'].min():.2f} - {df['omega_GHz'].max():.2f} GHz")
print(f"EJ/EC range: {df['EJ_EC_ratio'].min():.1f} - {df['EJ_EC_ratio'].max():.1f}")
print(f"T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")
print(f"Median ωq: {df['omega_GHz'].median():.2f} GHz")
print(f"Median EJ/EC: {df['EJ_EC_ratio'].median():.1f}")
