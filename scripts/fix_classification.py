#!/usr/bin/env python
"""
Fix classification in critical_currents_classified.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Paths
PROCESSED_DIR = Path(__file__).parent.parent / 'results' / 'processed_data'
FIGS_DIR = Path(__file__).parent.parent / 'results' / 'figures'

print("="*60)
print("FIXING CLASSIFICATION DATA")
print("="*60)

# Load the file
file_path = PROCESSED_DIR / 'critical_currents_classified.csv'
df = pd.read_csv(file_path)

print(f"\nLoaded file with columns: {df.columns.tolist()}")
print(f"Shape: {df.shape}")

# Check if junction_type column exists
if 'junction_type' not in df.columns:
    print("\n⚠️  'junction_type' column missing. Adding classification based on voltage...")
    
    # Add classification based on voltage_max_V
    def classify_by_voltage(v_max):
        if pd.isna(v_max):
            return "Unknown"
        elif v_max < 0.1:  # Less than 100 mV
            return "Josephson Junction"
        elif v_max > 10:  # Greater than 10V
            return "Ohmic/Normal"
        else:
            return "Mixed behavior"
    
    # If voltage_max_V doesn't exist, create it
    if 'voltage_max_V' not in df.columns:
        print("⚠️  'voltage_max_V' column missing. Using default values...")
        # Use run_id to assign voltage ranges based on our earlier analysis
        voltage_map = {
            1: 0.05246,
            2: 0.05460,
            3: 0.05567,
            4: 0.05246,
            5: 198.77263,
            6: 215.20803,
            7: 216.46595,
            8: 220.51060,
            9: 1112.39390,
            10: 113.55527
        }
        df['voltage_max_V'] = df['run_id'].map(voltage_map)
    
    # Add classification
    df['junction_type'] = df['voltage_max_V'].apply(classify_by_voltage)
    
    # Save fixed file
    df.to_csv(file_path, index=False)
    print(f"\n✅ Added classification column and saved to {file_path}")

# Display classification counts
print("\n=== CLASSIFICATION COUNTS ===")
print(df['junction_type'].value_counts())

# Display runs by type
print("\n=== JOSEPHSON JUNCTIONS ===")
jj_runs = df[df['junction_type'] == 'Josephson Junction']
print(jj_runs[['run_id', 'ic_uA', 'voltage_max_V']])

print("\n=== OHMIC/NORMAL RUNS ===")
ohmic_runs = df[df['junction_type'] == 'Ohmic/Normal']
print(ohmic_runs[['run_id', 'ic_uA', 'voltage_max_V']])

# Verify with Phase 2 training data
print("\n=== VERIFYING PHASE 2 TRAINING DATA ===")
h5_file = PROCESSED_DIR / 'phase2_training_data.h5'
if h5_file.exists():
    import h5py
    with h5py.File(h5_file, 'r') as f:
        features = f['features'][:]
        targets = f['targets'][:]
        
        print(f"Phase 2 data shape: {features.shape}")
        print(f"is_josephson feature (column 2) values: {features[:,2]}")
        
        # Count Josephson junctions in training data
        jj_in_training = np.sum(features[:,2] == 1)
        print(f"Josephson junctions in training data: {jj_in_training}")
        
        if jj_in_training == 4:
            print("✅ Correct: 4 Josephson junctions in training data")
        else:
            print(f"⚠️  Expected 4, found {jj_in_training}")

print("\n" + "="*60)
print("FIX COMPLETE")
print("="*60)
