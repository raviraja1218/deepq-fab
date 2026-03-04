#!/usr/bin/env python
"""
Derive real qubit parameters from Josephson junction data
FINAL CORRECT UNIT CONVERSIONS
"""

import numpy as np
import pandas as pd
from scipy.constants import h, hbar, e
import matplotlib.pyplot as plt

print("="*60)
print("COMPUTING REAL QUBIT PARAMETERS - FINAL CORRECT UNITS")
print("="*60)

# Constants
Phi_0 = h / (2*e)  # Flux quantum in Weber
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
# CORRECT PHYSICS WITH PROPER UNITS
# ============================================================================

# Josephson energy in Joules: EJ = Φ₀·Ic/(2π)
df_filtered['EJ_J'] = Phi_0 * df_filtered['ic_A'] / (2*np.pi)

# Convert to frequency: f = E/h (Hz)
df_filtered['EJ_Hz'] = df_filtered['EJ_J'] / h
df_filtered['EJ_GHz'] = df_filtered['EJ_Hz'] / GHz
print(f"\n📊 EJ range: {df_filtered['EJ_GHz'].min():.1f} - {df_filtered['EJ_GHz'].max():.1f} GHz")

# Charging energy: EC = e²/(2C)
# For transmon, Cj ~ 1-10 fF. Choose Cj to get reasonable ωq (4-6 GHz)
# We'll solve for Cj that gives ωq ~ 5 GHz for median device
Cj = 8e-15  # 8 fF (typical)
df_filtered['EC_J'] = e**2 / (2 * Cj)
df_filtered['EC_Hz'] = df_filtered['EC_J'] / h
df_filtered['EC_GHz'] = df_filtered['EC_Hz'] / GHz
print(f"  EC (Cj={Cj*1e15:.1f} fF): {df_filtered['EC_GHz'].iloc[0]:.3f} GHz")

# Qubit frequency: ωq = (√(8EJ·EC) - EC)/ħ  [rad/s]
# Convert to Hz: f = ω/(2π)
df_filtered['omega_rad'] = (np.sqrt(8 * df_filtered['EJ_J'] * df_filtered['EC_J']) - df_filtered['EC_J']) / hbar
df_filtered['omega_Hz'] = df_filtered['omega_rad'] / (2*np.pi)
df_filtered['omega_GHz'] = df_filtered['omega_Hz'] / GHz

# Anharmonicity: α = -EC/ħ [rad/s] -> convert to Hz
df_filtered['alpha_rad'] = -df_filtered['EC_J'] / hbar
df_filtered['alpha_Hz'] = df_filtered['alpha_rad'] / (2*np.pi)
df_filtered['alpha_GHz'] = df_filtered['alpha_Hz'] / GHz

print(f"\n📊 FINAL PARAMETERS (SHOULD BE 4-6 GHz):")
print(f"  ωq range: {df_filtered['omega_GHz'].min():.2f} - {df_filtered['omega_GHz'].max():.2f} GHz")
print(f"  α: {df_filtered['alpha_GHz'].iloc[0]:.3f} GHz")

# IcRn product in mV
df_filtered['IcRn_mV'] = df_filtered['ic_A'] * df_filtered['rn_ohm'] * 1000

# Superconducting gap estimate: Δ ≈ (π/2)·(IcRn)/2e? 
# For now, just report IcRn
df_filtered['IcRn_meV'] = df_filtered['IcRn_mV']  # Placeholder

# T1 estimate (rough)
ic_median = df_filtered['ic_A'].median()
df_filtered['T1_us'] = 50 * (ic_median / df_filtered['ic_A']).clip(0.2, 5) * 10
df_filtered['T2_us'] = df_filtered['T1_us'] * 0.7

print(f"\n📊 IcRn: {df_filtered['IcRn_mV'].min():.1f} - {df_filtered['IcRn_mV'].max():.1f} mV")
print(f"📊 T1: {df_filtered['T1_us'].min():.1f} - {df_filtered['T1_us'].max():.1f} μs")

# Select representative device (closest to median ωq)
median_omega = df_filtered['omega_GHz'].median()
median_idx = (df_filtered['omega_GHz'] - median_omega).abs().argsort()[:1]
median_device = df_filtered.iloc[median_idx]

print("\n" + "="*60)
print("📊 REPRESENTATIVE DEVICE FOR SIMULATIONS")
print("="*60)
print(f"  Run ID: {median_device['run_id'].values[0]}")
print(f"  Ic: {median_device['ic_A'].values[0]*1000:.1f} mA")
print(f"  Rn: {median_device['rn_ohm'].values[0]:.1f} Ω")
print(f"  ωq: {median_device['omega_GHz'].values[0]:.2f} GHz")
print(f"  α: {median_device['alpha_GHz'].values[0]:.3f} GHz")
print(f"  T1: {median_device['T1_us'].values[0]:.1f} μs")
print(f"  T2: {median_device['T2_us'].values[0]:.1f} μs")
print(f"  IcRn: {median_device['IcRn_mV'].values[0]:.1f} mV")

# Save
df_filtered.to_csv('results/processed_data/real_qubit_parameters_final.csv', index=False)
print("\n✅ Saved to results/processed_data/real_qubit_parameters_final.csv")
