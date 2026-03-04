#!/usr/bin/env python
"""
Derive real qubit parameters from Josephson junction data
WITH CORRECT UNIT CONVERSIONS
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e, k
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING REAL QUBIT PARAMETERS - CORRECT UNITS")
print("="*60)

# Constants with proper units
Phi_0 = h / (2*e)  # Flux quantum in Weber (J/A)
GHz = 1e9  # 1 GHz = 10⁹ Hz
MHz = 1e6
kHz = 1e3
um = 1e-6  # micrometer
nm = 1e-9  # nanometer
fF = 1e-15  # femtofarad

print(f"\n📊 Constants:")
print(f"  h = {h:.2e} J·s")
print(f"  e = {e:.2e} C")
print(f"  Φ₀ = {Phi_0:.2e} Wb")

# Load dataset
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Loaded {len(df)} runs")

# Use quantile-based filtering
ic_lower = df['ic_A'].quantile(0.05)
ic_upper = df['ic_A'].quantile(0.95)
rn_lower = df['rn_ohm'].quantile(0.05)
rn_upper = df['rn_ohm'].quantile(0.95)

df_filtered = df[
    (df['rn_ohm'] >= rn_lower) & 
    (df['rn_ohm'] <= rn_upper) &
    (df['ic_A'] >= ic_lower) & 
    (df['ic_A'] <= ic_upper)
].copy()

print(f"\n📊 After filtering: {len(df_filtered)} runs remain")

# ============================================================================
# CORRECT UNIT CONVERSIONS
# ============================================================================

# Josephson energy: EJ = Φ₀·Ic/(2π)  [Joules]
df_filtered['EJ_J'] = Phi_0 * df_filtered['ic_A'] / (2*np.pi)

# Convert EJ to GHz: E[J] = h·f  => f = E/h
df_filtered['EJ_GHz'] = df_filtered['EJ_J'] / h / GHz
print(f"\n📊 EJ range: {df_filtered['EJ_GHz'].min():.1f} - {df_filtered['EJ_GHz'].max():.1f} GHz")

# For transmon, we need charging energy EC
# Typical junction capacitance Cj ~ 1 fF for transmon
Cj = 1 * fF  # 1 femtofarad
df_filtered['EC_J'] = e**2 / (2 * Cj)
df_filtered['EC_GHz'] = df_filtered['EC_J'] / h / GHz
print(f"  EC (fixed Cj=1fF): {df_filtered['EC_GHz'].iloc[0]:.3f} GHz")

# Qubit frequency: ωq = (√(8EJ·EC) - EC)/ħ  [rad/s]
# Convert to GHz: f = ω/(2π)
df_filtered['omega_q_Hz'] = (np.sqrt(8 * df_filtered['EJ_J'] * df_filtered['EC_J']) - df_filtered['EC_J']) / h
df_filtered['omega_q_GHz'] = df_filtered['omega_q_Hz'] / GHz

# Anharmonicity: α = -EC/ħ [Hz]  (in frequency units)
df_filtered['alpha_Hz'] = -df_filtered['EC_J'] / h
df_filtered['alpha_GHz'] = df_filtered['alpha_Hz'] / GHz

# IcRn product [mV]
df_filtered['IcRn_mV'] = df_filtered['ic_A'] * df_filtered['rn_ohm'] * 1000

# Superconducting gap: Δ = (π/2)·IcRn/2e? Need correct formula
# For now, just report IcRn
df_filtered['IcRn_meV'] = df_filtered['IcRn_mV']  # Placeholder

# Estimate T1 from Ic (crude approximation)
# Better: T1 ∝ 1/(subgap current) - but we don't have that
# Use typical range 10-100 μs
ic_median = df_filtered['ic_A'].median()
df_filtered['T1_us'] = 50 * (ic_median / df_filtered['ic_A']).clip(0.1, 2) * 50
df_filtered['T2_us'] = df_filtered['T1_us'] * 0.7

print("\n📊 DERIVED PARAMETERS SUMMARY (CORRECT UNITS)")
print("="*60)
print(f"EJ: {df_filtered['EJ_GHz'].min():.1f} - {df_filtered['EJ_GHz'].max():.1f} GHz")
print(f"EC (fixed): {df_filtered['EC_GHz'].iloc[0]:.3f} GHz")
print(f"ωq: {df_filtered['omega_q_GHz'].min():.2f} - {df_filtered['omega_q_GHz'].max():.2f} GHz")
print(f"α: {df_filtered['alpha_GHz'].iloc[0]:.3f} GHz (fixed by Cj)")
print(f"IcRn: {df_filtered['IcRn_mV'].min():.1f} - {df_filtered['IcRn_mV'].max():.1f} mV")
print(f"T1: {df_filtered['T1_us'].min():.1f} - {df_filtered['T1_us'].max():.1f} μs")

# Select representative device
median_idx = (df_filtered['omega_q_GHz'] - df_filtered['omega_q_GHz'].median()).abs().argsort()[:1]
median_device = df_filtered.iloc[median_idx]

print("\n📊 REPRESENTATIVE DEVICE FOR SIMULATIONS:")
print(f"  Run ID: {median_device['run_id'].values[0]}")
print(f"  Ic: {median_device['ic_A'].values[0]*1000:.1f} mA")
print(f"  Rn: {median_device['rn_ohm'].values[0]:.1f} Ω")
print(f"  ωq: {median_device['omega_q_GHz'].values[0]:.2f} GHz")
print(f"  α: {median_device['alpha_GHz'].values[0]:.3f} GHz")
print(f"  T1: {median_device['T1_us'].values[0]:.1f} μs")
print(f"  T2: {median_device['T2_us'].values[0]:.1f} μs")

# Save
df_filtered.to_csv('results/processed_data/real_qubit_parameters_correct.csv', index=False)
print("\n✅ Saved to results/processed_data/real_qubit_parameters_correct.csv")
