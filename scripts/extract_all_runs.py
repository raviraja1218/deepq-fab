#!/usr/bin/env python
"""
Extract ALL 163 measurement runs with full metadata
For Nature Nanotechnology paper
"""

import sqlite3
import pandas as pd
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Paths
DB_PATH = Path.home() / 'Research/Datasets/Quantum/JosephsonJunction_AFM/Supercurrent, Multiple Andreev Reflections and Shapiro Steps in InAs Nanosheet Josephson Junctions/YSL20220907.db'
PROCESSED_DIR = Path('results/processed_data')
FIGURES_DIR = Path('results/figures')

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("EXTRACTING ALL 163 MEASUREMENT RUNS")
print("="*60)

# Connect to database
conn = sqlite3.connect(DB_PATH)

# Get all runs with their result tables
runs_df = pd.read_sql("""
    SELECT run_id, name, run_timestamp, exp_id, result_table_name, parameters
    FROM runs 
    WHERE result_table_name IS NOT NULL
    ORDER BY run_id
""", conn)

print(f"\n📊 Found {len(runs_df)} runs with data tables")

# Parse parameters JSON to extract experimental conditions
def parse_parameters(params_json):
    """Extract temperature, field, gate from JSON"""
    if params_json is None:
        return {}
    try:
        params = json.loads(params_json)
        # Look for common parameter names
        result = {}
        
        # Temperature
        for key in ['temperature', 'T', 'temp', 'sample_T', 'MC_T']:
            if key in params:
                result['temperature'] = float(params[key])
                break
        
        # Magnetic field
        for key in ['magnetic_field', 'B', 'field', 'B_field']:
            if key in params:
                result['magnetic_field'] = float(params[key])
                break
        
        # Gate voltage
        for key in ['gate_voltage', 'Vg', 'gate', 'V_gate']:
            if key in params:
                result['gate_voltage'] = float(params[key])
                break
        
        return result
    except:
        return {}

# Parse conditions for all runs
conditions = []
for _, row in runs_df.iterrows():
    cond = parse_parameters(row['parameters'])
    cond['run_id'] = row['run_id']
    cond['table_name'] = row['result_table_name']
    conditions.append(cond)

conditions_df = pd.DataFrame(conditions)
print(f"\n📊 Runs with temperature data: {conditions_df['temperature'].notna().sum()}")
print(f"📊 Runs with magnetic field data: {conditions_df['magnetic_field'].notna().sum()}")
print(f"📊 Runs with gate voltage data: {conditions_df['gate_voltage'].notna().sum()}")

# Function to extract I-V data
def extract_iv_data(table_name):
    """Extract I-V curve from result table"""
    try:
        quoted = f'"{table_name}"'
        df = pd.read_sql(f"SELECT Currentbias, Vmeasure FROM {quoted}", conn)
        if len(df) > 0:
            # Remove NaN rows
            df = df.dropna()
            return df
    except Exception as e:
        print(f"Error extracting {table_name}: {e}")
    return None

# Extract critical current using multiple methods
def extract_critical_currents(df, method='threshold'):
    """Extract Ic using multiple methods"""
    if df is None or len(df) < 10:
        return None, None, None
    
    # Sort by current
    df_sorted = df.sort_values('Currentbias')
    current = df_sorted['Currentbias'].values
    voltage = df_sorted['Vmeasure'].values
    
    results = {}
    
    # Method 1: Voltage threshold (1 μV)
    v_threshold = 1e-6
    idx = np.where(np.abs(voltage) > v_threshold)[0]
    if len(idx) > 0:
        results['ic_threshold'] = abs(current[idx[0]])
    
    # Method 2: dV/dI peak
    dVdI = np.gradient(voltage, current)
    peak_idx = np.argmax(np.abs(dVdI[10:-10])) + 10  # Avoid edges
    if peak_idx < len(current):
        results['ic_peak'] = abs(current[peak_idx])
    
    # Method 3: Linear fit in resistive region
    resistive_idx = np.where(np.abs(voltage) > 1e-3)[0]
    if len(resistive_idx) > 5:
        from scipy import stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            current[resistive_idx[-20:]], 
            voltage[resistive_idx[-20:]]
        )
        results['rn'] = slope  # Normal resistance
        results['icrn_product'] = results.get('ic_threshold', 0) * slope if 'ic_threshold' in results else None
    
    return results

# Extract all runs
print("\n🔄 Extracting all runs...")
all_data = []
valid_runs = 0

for idx, row in runs_df.iterrows():
    if idx % 20 == 0:
        print(f"  Processing run {idx+1}/{len(runs_df)}")
    
    iv_data = extract_iv_data(row['result_table_name'])
    if iv_data is not None and len(iv_data) > 50:  # Minimum points
        params = extract_critical_currents(iv_data)
        if params and 'ic_threshold' in params:
            valid_runs += 1
            run_data = {
                'run_id': row['run_id'],
                'table_name': row['result_table_name'],
                'ic_A': params['ic_threshold'],
                'ic_uA': params['ic_threshold'] * 1e6,
                'rn_ohm': params.get('rn', None),
                'icrn_product': params.get('icrn_product', None),
                'ic_peak': params.get('ic_peak', None),
                'data_points': len(iv_data),
                'temperature': conditions_df.loc[idx, 'temperature'] if idx < len(conditions_df) else None,
                'magnetic_field': conditions_df.loc[idx, 'magnetic_field'] if idx < len(conditions_df) else None,
                'gate_voltage': conditions_df.loc[idx, 'gate_voltage'] if idx < len(conditions_df) else None,
            }
            all_data.append(run_data)

# Create final dataset
df_final = pd.DataFrame(all_data)
print(f"\n✅ Successfully extracted {len(df_final)} valid runs")

# Classify junctions by IcRn product
df_final['junction_type'] = 'Unknown'
if 'icrn_product' in df_final.columns:
    # Josephson junctions have significant IcRn (superconducting gap)
    median_icrn = df_final['icrn_product'].median()
    df_final.loc[df_final['icrn_product'] > median_icrn/2, 'junction_type'] = 'Josephson Junction'
    df_final.loc[df_final['icrn_product'] <= median_icrn/2, 'junction_type'] = 'Ohmic/Normal'

# Save full dataset
df_final.to_csv(PROCESSED_DIR / 'all_runs_complete.csv', index=False)
print(f"\n✅ Saved to {PROCESSED_DIR / 'all_runs_complete.csv'}")

# Summary statistics
print("\n📊 DATASET SUMMARY")
print("="*60)
print(f"Total valid runs: {len(df_final)}")
print(f"Josephson junctions: {(df_final['junction_type'] == 'Josephson Junction').sum()}")
print(f"Ohmic/Normal: {(df_final['junction_type'] == 'Ohmic/Normal').sum()}")
print(f"\nTemperature sweeps: {df_final['temperature'].notna().sum()}")
print(f"Magnetic field sweeps: {df_final['magnetic_field'].notna().sum()}")
print(f"Gate voltage sweeps: {df_final['gate_voltage'].notna().sum()}")

# Create publication figure
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Ic distribution
axes[0,0].hist(df_final['ic_uA']/1000, bins=20, edgecolor='black', alpha=0.7)
axes[0,0].set_xlabel('Critical Current (mA)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title(f'Ic Distribution (N={len(df_final)})')
axes[0,0].grid(True, alpha=0.3)

# IcRn product
if 'icrn_product' in df_final.columns:
    axes[0,1].hist(df_final['icrn_product'].dropna()*1e3, bins=20, edgecolor='black', alpha=0.7)
    axes[0,1].set_xlabel('IcRn (mV)')
    axes[0,1].set_ylabel('Count')
    axes[0,1].set_title('IcRn Product Distribution')
    axes[0,1].grid(True, alpha=0.3)

# Temperature dependence
temp_data = df_final[df_final['temperature'].notna()]
if len(temp_data) > 0:
    axes[1,0].scatter(temp_data['temperature'], temp_data['ic_uA']/1000, alpha=0.6)
    axes[1,0].set_xlabel('Temperature (K)')
    axes[1,0].set_ylabel('Ic (mA)')
    axes[1,0].set_title('Ic vs Temperature')
    axes[1,0].grid(True, alpha=0.3)

# Gate dependence
gate_data = df_final[df_final['gate_voltage'].notna()]
if len(gate_data) > 0:
    axes[1,1].scatter(gate_data['gate_voltage'], gate_data['ic_uA']/1000, alpha=0.6)
    axes[1,1].set_xlabel('Gate Voltage (V)')
    axes[1,1].set_ylabel('Ic (mA)')
    axes[1,1].set_title('Ic vs Gate Voltage')
    axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'fig1_dataset_summary.png', dpi=300)
plt.savefig(FIGURES_DIR / 'fig1_dataset_summary.pdf')
print(f"\n✅ Figure saved to {FIGURES_DIR / 'fig1_dataset_summary.png'}")

conn.close()
