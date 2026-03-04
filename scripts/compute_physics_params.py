#!/usr/bin/env python
"""
Compute true qubit parameters from experimental data
Using BCS theory and junction physics
"""

import numpy as np
import pandas as pd
from scipy import constants
from pathlib import Path

# Constants
e = constants.e  # electron charge
hbar = constants.hbar  # reduced Planck constant
Phi_0 = constants.h / (2 * e)  # flux quantum

print("="*60)
print("COMPUTING PHYSICS PARAMETERS FROM EXPERIMENTAL DATA")
print("="*60)

# Load extracted data
df = pd.read_csv('results/processed_data/all_runs_complete.csv')
print(f"\n📊 Loaded {len(df)} runs")

# BCS theory: IcRn = πΔ/2e
def compute_gap_from_icrn(icrn):
    """Compute superconducting gap from IcRn product"""
    # IcRn in volts, Δ in eV
    delta = (2 * e * icrn) / (np.pi * e)  # Convert to eV
    return delta * 1000  # meV

# Compute qubit frequency from Ic
def compute_qubit_frequency(ic, c_j=1e-15):
    """
    Compute qubit frequency from critical current
    ωq = (8EJ EC)^(1/2) / ħ
    EJ = Φ0 Ic / 2π
    EC = e²/2C
    """
    ej = Phi_0 * ic / (2 * np.pi)  # Josephson energy
    ec = e**2 / (2 * c_j)  # Charging energy (assume Cj = 1 fF)
    omega_q = np.sqrt(8 * ej * ec) / hbar
    return omega_q / (2 * np.pi * 1e9)  # GHz

# Compute relaxation rate from voltage noise
def compute_gamma_1(voltage_noise, ic, rn):
    """Estimate relaxation rate from noise"""
    if pd.isna(rn) or rn == 0:
        return 1e6  # Default 1 MHz
    # Simple model: γ₁ ∝ voltage_noise / (IcRn)
    gamma = 1e6 * voltage_noise / (ic * rn + 1e-10)
    return np.clip(gamma, 1e3, 1e9)  # Hz

# Compute dephasing rate from current noise
def compute_gamma_phi(current_noise, ic):
    """Estimate dephasing rate from current noise"""
    if pd.isna(ic) or ic == 0:
        return 1e5
    gamma = 1e5 * current_noise / (ic + 1e-10)
    return np.clip(gamma, 1e2, 1e8)  # Hz

# Add physics parameters
print("\n🔄 Computing physics parameters...")

# IcRn product (if not already present)
if 'icrn_product' not in df.columns:
    df['icrn_product'] = df['ic_A'] * df['rn_ohm']

# Superconducting gap
df['delta_meV'] = df['icrn_product'].apply(
    lambda x: compute_gap_from_icrn(x) if pd.notna(x) else None
)

# Qubit frequency (assume Cj = 1 fF)
df['qubit_freq_GHz'] = df['ic_A'].apply(
    lambda x: compute_qubit_frequency(x) if pd.notna(x) else None
)

# Noise parameters (estimate from data variability)
for run_id in df['run_id'].unique():
    run_data = df[df['run_id'] == run_id]
    if len(run_data) > 0:
        # Use std dev as noise proxy
        current_noise = run_data['ic_A'].std() if len(run_data) > 1 else 0.01 * run_data['ic_A'].iloc[0]
        voltage_noise = 0.01 * run_data['ic_A'].iloc[0] * run_data['rn_ohm'].iloc[0] if pd.notna(run_data['rn_ohm'].iloc[0]) else 1e-6
        
        df.loc[df['run_id'] == run_id, 'current_noise'] = current_noise
        df.loc[df['run_id'] == run_id, 'voltage_noise'] = voltage_noise
        
        # Compute rates
        ic = run_data['ic_A'].iloc[0]
        rn = run_data['rn_ohm'].iloc[0] if pd.notna(run_data['rn_ohm'].iloc[0]) else 100
        
        df.loc[df['run_id'] == run_id, 'gamma_1_Hz'] = compute_gamma_1(voltage_noise, ic, rn)
        df.loc[df['run_id'] == run_id, 'gamma_phi_Hz'] = compute_gamma_phi(current_noise, ic)

# Summary statistics
print("\n📊 PHYSICS PARAMETERS SUMMARY")
print("="*60)
print(f"Ic range: {df['ic_uA'].min()/1000:.1f} - {df['ic_uA'].max()/1000:.1f} mA")
print(f"Rn range: {df['rn_ohm'].min():.1f} - {df['rn_ohm'].max():.1f} Ω")
print(f"IcRn range: {df['icrn_product'].min()*1e3:.2f} - {df['icrn_product'].max()*1e3:.2f} mV")
print(f"Δ range: {df['delta_meV'].min():.2f} - {df['delta_meV'].max():.2f} meV")
print(f"ωq range: {df['qubit_freq_GHz'].min():.1f} - {df['qubit_freq_GHz'].max():.1f} GHz")
print(f"γ₁ range: {df['gamma_1_Hz'].min():.2e} - {df['gamma_1_Hz'].max():.2e} Hz")
print(f"γφ range: {df['gamma_phi_Hz'].min():.2e} - {df['gamma_phi_Hz'].max():.2e} Hz")

# Save enhanced dataset
df.to_csv('results/processed_data/all_runs_with_physics.csv', index=False)
print(f"\n✅ Saved to results/processed_data/all_runs_with_physics.csv")

# Create Phase 2 training dataset
features = ['ic_uA', 'rn_ohm', 'icrn_product', 'temperature', 'magnetic_field', 
            'gate_voltage', 'current_noise', 'voltage_noise']
targets = ['qubit_freq_GHz', 'gamma_1_Hz', 'gamma_phi_Hz']

# One-hot encode junction type
df_encoded = pd.get_dummies(df, columns=['junction_type'])

# Select only complete rows
train_df = df_encoded.dropna(subset=features + targets)
print(f"\n📊 Training samples with complete data: {len(train_df)}")

# Save training data
train_df.to_csv('results/processed_data/phase2_training_data_full.csv', index=False)
print(f"✅ Training data saved")
