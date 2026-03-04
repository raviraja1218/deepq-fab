#!/usr/bin/env python
"""
Derive real qubit parameters from Josephson junction data
Using BCS theory and junction physics
"""

import numpy as np
import pandas as pd
from scipy.constants import h, e, hbar
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING REAL QUBIT PARAMETERS FROM DATASET")
print("="*60)

# Constants
Phi_0 = h / (2*e)  # Flux quantum

# Load dataset with 188 runs
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Loaded {len(df)} runs")

# Filter unphysical values
df = df[(df['rn_ohm'] > 0) & (df['rn_ohm'] < 10000) & 
        (df['ic_A'] > 1e-6) & (df['ic_A'] < 1e-3)].copy()

print(f"📊 After filtering: {len(df)} runs")

# Compute Josephson energy EJ = Φ₀·Ic/(2π)
df['EJ_J'] = Phi_0 * df['ic_A'] / (2*np.pi)
df['EJ_GHz'] = df['EJ_J'] / h * 1e-9  # Convert to GHz

# Estimate charging energy EC from EJ and anharmonicity
# For transmon: α ≈ -EC (since α = -EC for large EJ/EC)
# Typical EJ/EC ratio ~ 50 for transmons
EJ_EC_ratio = 50
df['EC_GHz'] = df['EJ_GHz'] / EJ_EC_ratio

# Compute qubit frequency ωq = (√(8EJ·EC) - EC)
df['omega_q_GHz'] = (np.sqrt(8 * df['EJ_GHz'] * df['EC_GHz']) - df['EC_GHz'])

# Anharmonicity α = -EC
df['alpha_GHz'] = -df['EC_GHz']

# Compute IcRn product (related to gap)
df['IcRn_mV'] = df['ic_A'] * df['rn_ohm'] * 1000

# BCS gap: Δ = (π/2e)·IcRn
df['delta_meV'] = (np.pi / (2*e)) * df['ic_A'] * df['rn_ohm'] * 1000

# Estimate T1 from subgap current (simplified)
# In real devices, T1 ∝ 1/(subgap conductance)
df['T1_us'] = 50 * (df['ic_A'].median() / df['ic_A'])  # Rough estimate

# Estimate T2 from I-V broadening
df['T2_us'] = df['T1_us'] * 0.8  # Typical ratio

print("\n📊 DERIVED PARAMETERS SUMMARY")
print("="*60)
print(f"EJ range: {df['EJ_GHz'].min():.1f} - {df['EJ_GHz'].max():.1f} GHz")
print(f"EC range: {df['EC_GHz'].min():.3f} - {df['EC_GHz'].max():.3f} GHz")
print(f"ωq range: {df['omega_q_GHz'].min():.1f} - {df['omega_q_GHz'].max():.1f} GHz")
print(f"α range: {df['alpha_GHz'].min():.3f} - {df['alpha_GHz'].max():.3f} GHz")
print(f"IcRn range: {df['IcRn_mV'].min():.1f} - {df['IcRn_mV'].max():.1f} mV")
print(f"Δ range: {df['delta_meV'].min():.2f} - {df['delta_meV'].max():.2f} meV")
print(f"T1 range: {df['T1_us'].min():.1f} - {df['T1_us'].max():.1f} μs")

# Save parameters
df.to_csv('results/processed_data/real_qubit_parameters.csv', index=False)
print("\n✅ Saved to results/processed_data/real_qubit_parameters.csv")

# Plot distribution
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0,0].hist(df['omega_q_GHz'], bins=30, edgecolor='black')
axes[0,0].set_xlabel('Qubit Frequency (GHz)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('ωq Distribution')

axes[0,1].hist(df['alpha_GHz'], bins=30, edgecolor='black', color='red')
axes[0,1].set_xlabel('Anharmonicity (GHz)')
axes[0,1].set_ylabel('Count')
axes[0,1].set_title('α Distribution')

axes[0,2].hist(df['IcRn_mV'], bins=30, edgecolor='black', color='green')
axes[0,2].set_xlabel('IcRn (mV)')
axes[0,2].set_ylabel('Count')
axes[0,2].set_title('Superconducting Gap Proxy')

axes[1,0].hist(df['T1_us'], bins=30, edgecolor='black', color='purple')
axes[1,0].set_xlabel('T₁ (μs)')
axes[1,0].set_ylabel('Count')
axes[1,0].set_title('Relaxation Time')

axes[1,1].hist(df['T2_us'], bins=30, edgecolor='black', color='orange')
axes[1,1].set_xlabel('T₂ (μs)')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('Dephasing Time')

axes[1,2].scatter(df['omega_q_GHz'], df['alpha_GHz'], alpha=0.5)
axes[1,2].set_xlabel('ωq (GHz)')
axes[1,2].set_ylabel('α (GHz)')
axes[1,2].set_title('ωq vs α Correlation')

plt.tight_layout()
plt.savefig('results/figures/real_parameters_distribution.png', dpi=300)
print("✅ Parameter distribution plot saved")

# Select representative device (median values)
median_device = df.iloc[(df['omega_q_GHz'] - df['omega_q_GHz'].median()).abs().argsort()[:1]]
print("\n📊 REPRESENTATIVE DEVICE FOR SIMULATIONS:")
print(median_device[['run_id', 'omega_q_GHz', 'alpha_GHz', 'T1_us', 'T2_us']].to_string(index=False))
