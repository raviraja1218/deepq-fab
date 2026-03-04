#!/usr/bin/env python
"""
Regenerate Phase 1 figures with proper plotting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import h5py

# Set style for publication
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / 'results'
FIGS_DIR = RESULTS_DIR / 'figures'
PROCESSED_DIR = RESULTS_DIR / 'processed_data'
TABLES_DIR = RESULTS_DIR / 'tables'

FIGS_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("REGENERATING PHASE 1 FIGURES")
print("="*60)

# Load the IV data from our earlier extraction
# We need to reconnect to the database and extract the actual IV curves
import sqlite3

# Path to database
db_path = Path.home() / 'Research/Datasets/Quantum/JosephsonJunction_AFM/Supercurrent, Multiple Andreev Reflections and Shapiro Steps in InAs Nanosheet Josephson Junctions/YSL20220907.db'

print(f"\nConnecting to database: {db_path}")
conn = sqlite3.connect(db_path)

# Load classification data
df_class = pd.read_csv(PROCESSED_DIR / 'critical_currents_classified.csv')
print(f"\nLoaded classification data with {len(df_class)} runs")

# Function to extract IV data for a specific run
def get_iv_data(run_id, table_name):
    """Extract IV data for a specific run"""
    try:
        # Quote table name for SQL
        quoted_table = f'"{table_name}"'
        query = f"SELECT Currentbias, Vmeasure FROM {quoted_table} ORDER BY id"
        df = pd.read_sql_query(query, conn)
        
        if len(df) > 0:
            # Convert to reasonable units
            df['current_mA'] = df['Currentbias'] * 1000  # A to mA
            df['voltage_mV'] = df['Vmeasure'] * 1000     # V to mV
            return df
    except Exception as e:
        print(f"Error extracting run {run_id}: {e}")
    return None

# ============================================================================
# FIGURE 1a: Best Josephson Junction
# ============================================================================
print("\n[1] Generating Figure 1a: Best Josephson Junction...")

# Get the first Josephson junction (Run 1)
jj_runs = df_class[df_class['junction_type'] == 'Josephson Junction']
best_run = jj_runs.iloc[0]

df_iv = get_iv_data(best_run['run_id'], best_run['table_name'])

if df_iv is not None:
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot the IV curve
    ax.plot(df_iv['current_mA'], df_iv['voltage_mV'], 
            'b-', linewidth=2, label=f'Run {int(best_run["run_id"])}')
    
    # Mark critical current
    ic_ma = best_run['ic_uA'] / 1000  # μA to mA
    ax.axvline(x=ic_ma, color='r', linestyle='--', linewidth=1.5,
               label=f'Ic = {ic_ma:.1f} mA')
    
    # Mark zero voltage region
    ax.fill_between([-ic_ma*1.1, ic_ma*1.1], -1, 1, 
                    alpha=0.1, color='yellow', label='Supercurrent region')
    
    ax.set_xlabel('Current (mA)', fontsize=12)
    ax.set_ylabel('Voltage (mV)', fontsize=12)
    ax.set_title(f'InAs Nanosheet Josephson Junction (Run {int(best_run["run_id"])})', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-ic_ma*1.5, ic_ma*1.5])
    
    # Add inset zoom
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
    
    axins = inset_axes(ax, width="40%", height="30%", loc='lower right')
    
    # Zoom near transition
    mask = (df_iv['current_mA'] > ic_ma*0.8) & (df_iv['current_mA'] < ic_ma*1.2)
    if mask.any():
        axins.plot(df_iv.loc[mask, 'current_mA'], df_iv.loc[mask, 'voltage_mV'], 
                  'b-', linewidth=2)
    axins.axvline(x=ic_ma, color='r', linestyle='--', alpha=0.7)
    axins.set_xlabel('I (mA)', fontsize=8)
    axins.set_ylabel('V (mV)', fontsize=8)
    axins.grid(True, alpha=0.3)
    
    mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="gray", linewidth=1)
    
    plt.tight_layout()
    
    # Save
    plt.savefig(FIGS_DIR / 'fig1a_josephson_iv.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGS_DIR / 'fig1a_josephson_iv.pdf', bbox_inches='tight')
    print(f"  ✅ Saved: {FIGS_DIR}/fig1a_josephson_iv.png")
    plt.close()
else:
    print("  ❌ Could not extract IV data for Figure 1a")

# ============================================================================
# FIGURE 1b: All Junctions Comparison
# ============================================================================
print("\n[2] Generating Figure 1b: All Junctions Comparison...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

# Panel 1: All Josephson Junctions
ax = axes[0]
for _, row in jj_runs.iterrows():
    df = get_iv_data(row['run_id'], row['table_name'])
    if df is not None:
        ax.plot(df['current_mA'], df['voltage_mV'], 
                linewidth=1.5, label=f'Run {int(row["run_id"])} (Ic={row["ic_uA"]/1000:.1f} mA)')
ax.set_xlabel('Current (mA)')
ax.set_ylabel('Voltage (mV)')
ax.set_title(f'Josephson Junctions ({len(jj_runs)} runs)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# Panel 2: All Ohmic Runs
ax = axes[1]
ohmic_runs = df_class[df_class['junction_type'] == 'Ohmic/Normal']
for _, row in ohmic_runs.iterrows():
    df = get_iv_data(row['run_id'], row['table_name'])
    if df is not None:
        # For ohmic, plot in V vs mA
        ax.plot(df['current_mA'], df['Vmeasure'], 
                linewidth=1.5, label=f'Run {int(row["run_id"])} (Ic={row["ic_uA"]/1000:.1f} mA)')
ax.set_xlabel('Current (mA)')
ax.set_ylabel('Voltage (V)')
ax.set_title(f'Ohmic/Normal Behavior ({len(ohmic_runs)} runs)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# Panel 3: Critical Current Histogram
ax = axes[2]
ic_values = df_class['ic_uA'].values / 1000  # mA
colors = ['blue' if t == 'Josephson Junction' else 'red' for t in df_class['junction_type']]
ax.hist(ic_values, bins=8, edgecolor='black', alpha=0.7, color='steelblue')
ax.set_xlabel('Critical Current (mA)')
ax.set_ylabel('Number of Junctions')
ax.set_title('Distribution of Critical Currents')
ax.grid(True, alpha=0.3)

# Panel 4: Ic vs Run ID
ax = axes[3]
for jtype, color in [('Josephson Junction', 'blue'), ('Ohmic/Normal', 'red')]:
    subset = df_class[df_class['junction_type'] == jtype]
    ax.scatter(subset['run_id'], subset['ic_uA']/1000, 
               color=color, s=100, alpha=0.7, edgecolors='black', linewidth=0.5,
               label=jtype)
ax.set_xlabel('Run ID')
ax.set_ylabel('Critical Current (mA)')
ax.set_title('Critical Current by Junction Type')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

plt.tight_layout()
plt.savefig(FIGS_DIR / 'fig1_junction_analysis.png', dpi=300, bbox_inches='tight')
plt.savefig(FIGS_DIR / 'fig1_junction_analysis.pdf', bbox_inches='tight')
print(f"  ✅ Saved: {FIGS_DIR}/fig1_junction_analysis.png")

# ============================================================================
# Additional: Individual IV curves for each Josephson junction
# ============================================================================
print("\n[3] Generating Individual Josephson Junction Plots...")

for _, row in jj_runs.iterrows():
    df = get_iv_data(row['run_id'], row['table_name'])
    if df is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(df['current_mA'], df['voltage_mV'], 'b-', linewidth=2)
        ax.axvline(x=row['ic_uA']/1000, color='r', linestyle='--', 
                  label=f'Ic = {row["ic_uA"]/1000:.1f} mA')
        ax.set_xlabel('Current (mA)')
        ax.set_ylabel('Voltage (mV)')
        ax.set_title(f'Josephson Junction - Run {int(row["run_id"])}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGS_DIR / f'fig_run{int(row["run_id"])}_iv.png', dpi=150)
        plt.close()
        print(f"  ✅ Saved: Run {int(row['run_id'])} IV curve")

conn.close()
print("\n" + "="*60)
print("FIGURE REGENERATION COMPLETE")
print("="*60)
