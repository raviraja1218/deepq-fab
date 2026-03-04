import pandas as pd
import matplotlib.pyplot as plt
import sqlite3
from pathlib import Path

# Connect to database
db_path = Path.home() / 'Research/Datasets/Quantum/JosephsonJunction_AFM/Supercurrent, Multiple Andreev Reflections and Shapiro Steps in InAs Nanosheet Josephson Junctions/YSL20220907.db'
conn = sqlite3.connect(db_path)

# Create figure
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

# Plot each Josephson junction zoomed to see transition
runs = [1, 2, 3, 4]
tables = ['results-1-1', 'results-1-2', 'results-1-3', 'results-1-4']
ics = [50.0, 50.0, 50.0, 41.6]

for i, (run, table, ic) in enumerate(zip(runs, tables, ics)):
    df = pd.read_sql(f'SELECT Currentbias, Vmeasure FROM "{table}"', conn)
    
    # Convert to mA and mV
    current_ma = df['Currentbias'] * 1000
    voltage_mv = df['Vmeasure'] * 1000
    
    ax = axes[i]
    ax.plot(current_ma, voltage_mv, 'b-', linewidth=1.5)
    ax.axvline(x=ic, color='r', linestyle='--', alpha=0.7, label=f'Ic={ic} mA')
    ax.set_xlabel('Current (mA)')
    ax.set_ylabel('Voltage (mV)')
    ax.set_title(f'Josephson Junction Run {run}')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-ic*1.5, ic*1.5])
    ax.legend()

plt.tight_layout()
plt.savefig('results/figures/josephson_zoom.png', dpi=300)
plt.show()
conn.close()
