"""
QCoDeS Database Extractor for InAs Josephson Junction Dataset
Extracts measurements, parameters, and metadata from .db files
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sqlite3
import json
from typing import Dict, List, Tuple, Optional

class QCoDeSExtractor:
    """Extract data from QCoDeS SQLite databases"""
    
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.conn = None
        self.runs = []
        self.connect()
        
    def connect(self):
        """Connect to SQLite database"""
        try:
            self.conn = sqlite3.connect(self.db_path)
            print(f"✓ Connected to {self.db_path.name}")
        except Exception as e:
            print(f"✗ Failed to connect: {e}")
            
    def list_runs(self):
        """List all measurement runs in database"""
        if not self.conn:
            return []
            
        query = """
        SELECT run_id, run_timestamp, name, exp_id 
        FROM runs 
        ORDER BY run_id
        """
        
        df = pd.read_sql_query(query, self.conn)
        self.runs = df.to_dict('records')
        
        print(f"\nFound {len(self.runs)} measurement runs:")
        for run in self.runs[:10]:  # Show first 10
            print(f"  Run {run['run_id']}: {run['name']} ({run['run_timestamp']})")
            
        return self.runs
    
    def get_run_parameters(self, run_id: int) -> Dict:
        """Get all parameters for a specific run"""
        query = f"""
        SELECT name, value FROM parameters 
        WHERE run_id = {run_id}
        """
        
        df = pd.read_sql_query(query, self.conn)
        params = dict(zip(df['name'], df['value']))
        return params
    
    def get_run_data(self, run_id: int) -> Dict:
        """Get measurement data for a specific run"""
        # Get data table info
        query = f"""
        SELECT * FROM data_{run_id} 
        LIMIT 10
        """
        
        try:
            df = pd.read_sql_query(query, self.conn)
            return df.to_dict('list')
        except:
            # Try alternative table naming
            query = f"""
            SELECT * FROM results_{run_id} 
            LIMIT 10
            """
            try:
                df = pd.read_sql_query(query, self.conn)
                return df.to_dict('list')
            except:
                print(f"No data table found for run {run_id}")
                return {}
    
    def extract_all_measurements(self) -> Dict:
        """Extract all measurements with their conditions"""
        measurements = {}
        
        for run in self.runs:
            run_id = run['run_id']
            params = self.get_run_parameters(run_id)
            data_sample = self.get_run_data(run_id)
            
            # Extract conditions from parameters
            conditions = {
                'temperature': self._extract_temperature(params),
                'magnetic_field': self._extract_field(params),
                'gate_voltage': self._extract_gate(params),
                'bias_current': self._extract_current(params),
                'run_name': run['name'],
                'timestamp': run['run_timestamp']
            }
            
            measurements[run_id] = {
                'conditions': conditions,
                'parameters': params,
                'data_structure': list(data_sample.keys()) if data_sample else []
            }
            
        return measurements
    
    def _extract_temperature(self, params: Dict) -> float:
        """Extract temperature from parameters"""
        temp_keys = ['temperature', 'T', 'temp', 'sample_temp', 'MC_T']
        for key in temp_keys:
            if key in params:
                try:
                    return float(params[key])
                except:
                    pass
        return None
        
    def _extract_field(self, params: Dict) -> float:
        """Extract magnetic field from parameters"""
        field_keys = ['magnetic_field', 'B', 'field', 'B_field']
        for key in field_keys:
            if key in params:
                try:
                    return float(params[key])
                except:
                    pass
        return None
        
    def _extract_gate(self, params: Dict) -> float:
        """Extract gate voltage from parameters"""
        gate_keys = ['gate_voltage', 'Vg', 'gate', 'V_gate']
        for key in gate_keys:
            if key in params:
                try:
                    return float(params[key])
                except:
                    pass
        return None
        
    def _extract_current(self, params: Dict) -> float:
        """Extract bias current from parameters"""
        current_keys = ['bias_current', 'I', 'current', 'I_bias']
        for key in current_keys:
            if key in params:
                try:
                    return float(params[key])
                except:
                    pass
        return None
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            
            
class DatasetBuilder:
    """Build structured dataset from extracted measurements"""
    
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.measurements = []
        
    def process_database(self, db_path: Path):
        """Process a single database file"""
        extractor = QCoDeSExtractor(db_path)
        extractor.list_runs()
        measurements = extractor.extract_all_measurements()
        extractor.close()
        
        return measurements
    
    def extract_iv_curves(self, db_path: Path, run_id: int) -> pd.DataFrame:
        """Extract full I-V curve for specific run"""
        conn = sqlite3.connect(db_path)
        
        # Try to get the data table
        try:
            query = f"SELECT * FROM data_{run_id}"
            df = pd.read_sql_query(query, conn)
            
            # Try to identify voltage and current columns
            voltage_cols = [col for col in df.columns if 'volt' in col.lower()]
            current_cols = [col for col in df.columns if 'curr' in col.lower()]
            
            if voltage_cols and current_cols:
                result = pd.DataFrame({
                    'voltage': df[voltage_cols[0]],
                    'current': df[current_cols[0]]
                })
            else:
                # If no clear labels, use first two columns
                result = pd.DataFrame({
                    'voltage': df.iloc[:, 0],
                    'current': df.iloc[:, 1]
                })
                
            conn.close()
            return result
            
        except Exception as e:
            print(f"Error extracting run {run_id}: {e}")
            conn.close()
            return None
    
    def build_training_dataset(self) -> pd.DataFrame:
        """Build final dataset for ML training"""
        # This will combine all measurements into a single DataFrame
        # with features (T, B, Vg) and targets (Ic, Rn, etc.)
        pass
