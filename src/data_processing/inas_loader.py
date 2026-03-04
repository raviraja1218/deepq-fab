"""
Loader for InAs Nanosheet Josephson Junction dataset
Handles the specific format of this Zenodo dataset
"""

import numpy as np
import pandas as pd
from pathlib import Path
import re
from typing import Dict, List, Tuple, Optional

class InAsJosephsonLoader:
    """Loader for InAs nanosheet Josephson junction dataset"""
    
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_files = []
        self.scan_files()
        
    def scan_files(self):
        """Find all relevant data files"""
        # Look for common data file extensions
        self.data_files = list(self.data_dir.rglob('*.txt')) + \
                          list(self.data_dir.rglob('*.dat')) + \
                          list(self.data_dir.rglob('*.csv'))
        print(f"Found {len(self.data_files)} data files")
        
    def extract_metadata_from_filename(self, filename: str) -> Dict:
        """Extract temperature, field, gate from filename"""
        metadata = {}
        
        # Look for temperature patterns like T=4K, 4.2K, 300mK
        temp_patterns = [
            r'T[\s=]*(\d+\.?\d*)\s*K',
            r'(\d+\.?\d*)\s*K',
            r'(\d+)\s*mK'
        ]
        
        for pattern in temp_patterns:
            match = re.search(pattern, filename, re.IGNORECASE)
            if match:
                if 'mK' in pattern:
                    metadata['temperature'] = float(match.group(1)) / 1000
                else:
                    metadata['temperature'] = float(match.group(1))
                break
                
        # Look for magnetic field patterns
        field_patterns = [
            r'B[\s=]*(\d+\.?\d*)\s*T',
            r'(\d+\.?\d*)\s*T',
            r'field[\s=]*(\d+\.?\d*)'
        ]
        
        for pattern in field_patterns:
            match = re.search(pattern, filename, re.IGNORECASE)
            if match:
                metadata['magnetic_field'] = float(match.group(1))
                break
                
        # Look for gate voltage patterns
        gate_patterns = [
            r'Vg[\s=]*(\d+\.?\d*)\s*V',
            r'gate[\s=]*(\d+\.?\d*)',
            r'(\d+\.?\d*)\s*Vg'
        ]
        
        for pattern in gate_patterns:
            match = re.search(pattern, filename, re.IGNORECASE)
            if match:
                metadata['gate_voltage'] = float(match.group(1))
                break
                
        return metadata
    
    def load_iv_curve(self, filepath: Path) -> pd.DataFrame:
        """Load I-V measurement data"""
        # Try different delimiters
        for delimiter in ['\t', ',', ' ']:
            try:
                # Try to read with pandas
                df = pd.read_csv(filepath, delimiter=delimiter, comment='#', 
                                 header=None, skipinitialspace=True)
                
                # If we have at least 2 columns, assume first is voltage, second is current
                if df.shape[1] >= 2:
                    df.columns = ['voltage', 'current'] + [f'col_{i}' for i in range(2, df.shape[1])]
                    return df
            except:
                continue
                
        # If pandas fails, try numpy
        try:
            data = np.loadtxt(filepath, comments='#')
            df = pd.DataFrame(data, columns=[f'col_{i}' for i in range(data.shape[1])])
            return df
        except:
            print(f"Could not load {filepath}")
            return None
    
    def extract_critical_current(self, iv_df: pd.DataFrame) -> float:
        """Extract Ic from I-V curve"""
        if iv_df is None:
            return None
            
        # Find where voltage jumps (superconducting to normal)
        if 'current' in iv_df.columns:
            current = iv_df['current'].values
            voltage = iv_df['voltage'].values
            
            # Find where voltage becomes non-zero (threshold)
            v_threshold = 1e-6  # 1 uV threshold
            switching_indices = np.where(np.abs(voltage) > v_threshold)[0]
            
            if len(switching_indices) > 0:
                ic_index = switching_indices[0]
                return abs(current[ic_index])
                
        return None
    
    def load_all_data(self) -> Dict:
        """Load all measurements into organized structure"""
        data_by_condition = {}
        
        for filepath in self.data_files:
            metadata = self.extract_metadata_from_filename(filepath.name)
            iv_data = self.load_iv_curve(filepath)
            ic = self.extract_critical_current(iv_data)
            
            # Create key from conditions
            temp = metadata.get('temperature', 'unknown')
            field = metadata.get('magnetic_field', 0)
            gate = metadata.get('gate_voltage', 0)
            
            key = f"T={temp}_B={field}_Vg={gate}"
            
            if key not in data_by_condition:
                data_by_condition[key] = []
                
            data_by_condition[key].append({
                'file': filepath.name,
                'metadata': metadata,
                'iv_data': iv_data,
                'critical_current': ic
            })
            
        return data_by_condition
