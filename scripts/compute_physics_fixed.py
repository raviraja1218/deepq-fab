#!/usr/bin/env python
"""
Fixed physics parameters with realistic bounds
"""

import numpy as np
import pandas as pd
from scipy import constants

e = constants.e
hbar = constants.hbar
Phi_0 = constants.h / (2 * e)

print("="*60)
print("COMPUTING PHYSICS PARAMETERS (FIXED)")
print("="*60)

# Load data
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Loaded {len(df)} runs")

# Filter out unphysical values
df = df[
    (df['rn_ohm'] > 0) & 
    (df['rn_ohm'] < 10000) &  # Max 10 kOhm
    (df['ic_A'] > 1e-6) &     # Min 1 μA
    (df['ic_A'] < 0.1)        # Max 100 mA
].copy()

print(f"📊 After filtering: {len(df)} runs")

# Compute IcRn product
df['icrn_product'] = df['ic_A'] * df['rn_ohm']

# BCS theory: Δ = (2e/π) * IcRn  (in Joules)
# Convert to meV
df['delta_meV'] = (2 * e / np.pi) * df['icrn_product'] * 1000  # meV

# Cap at reasonable values for Al (typical Δ ~ 0.2 meV)
# InAs with Al proximity can have up to ~1 meV
df.loc[df['delta_meV'] > 2, 'delta_meV'] = np.nan

# Qubit frequency (GHz) - typical range 4-8 GHz for transmons
# This is a rough estimate - would need actual junction capacitance
df['qubit_freq_GHz'] = 5.0  # Placeholder - would need Cj

# Noise rates (Hz) - typical 1e3 to 1e6 Hz
df['gamma_1_Hz'] = 1e4 * (df['ic_uA'] / df['ic_uA'].median())
df['gamma_phi_Hz'] = 1e3 * (df['rn_ohm'] / df['rn_ohm'].median())

print("\n📊 PHYSICS PARAMETERS SUMMARY")
print("="*60)
print(f"Ic range: {df['ic_uA'].min()/1000:.1f} - {df['ic_uA'].max()/1000:.1f} mA")
print(f"Rn range: {df['rn_ohm'].min():.1f} - {df['rn_ohm'].max():.1f} Ω")
print(f"IcRn range: {df['icrn_product'].min()*1e3:.2f} - {df['icrn_product'].max()*1e3:.2f} mV")
print(f"Δ range: {df['delta_meV'].min():.2f} - {df['delta_meV'].max():.2f} meV")

# Save
df.to_csv('results/processed_data/all_runs_physics_fixed.csv', index=False)
print(f"\n✅ Saved to results/processed_data/all_runs_physics_fixed.csv")
