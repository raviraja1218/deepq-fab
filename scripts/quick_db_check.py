import sqlite3
import pandas as pd
from pathlib import Path

db_path = Path("~/Research/Datasets/Quantum/JosephsonJunction_AFM/Supercurrent, Multiple Andreev Reflections and Shapiro Steps in InAs Nanosheet Josephson Junctions/YSL20220907.db").expanduser()

conn = sqlite3.connect(db_path)

# Check tables
tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)
print("Tables in database:")
print(tables)

# Check runs
runs = pd.read_sql("SELECT * FROM runs LIMIT 5", conn)
print("\nSample runs:")
print(runs)

# Check if data tables exist
for table in tables['name']:
    if table.startswith('data_') or table.startswith('results_'):
        sample = pd.read_sql(f"SELECT * FROM {table} LIMIT 3", conn)
        print(f"\n{table} sample:")
        print(sample.columns.tolist())

conn.close()
