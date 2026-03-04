"""
Smaller SIREN network for limited data (50k params)
"""

import torch
import torch.nn as nn
import numpy as np

class Sine(nn.Module):
    def __init__(self, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
    
    def forward(self, x):
        return torch.sin(self.omega_0 * x)

class SIRENLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights(is_first)
    
    def init_weights(self, is_first):
        with torch.no_grad():
            if is_first:
                bound = 1 / self.linear.in_features
                self.linear.weight.uniform_(-bound, bound)
            else:
                bound = np.sqrt(6 / self.linear.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)
    
    def forward(self, x):
        return self.linear(x)

class QPINN_SIREN_SMALL(nn.Module):
    """
    Small QPINN for limited data - 50k parameters
    """
    def __init__(self, input_dim=9, hidden_dim=64, num_layers=3, output_dim=160, omega_0=30.0):
        super().__init__()
        
        self.omega_0 = omega_0
        self.net = nn.ModuleList()
        
        # Input layer
        self.net.append(SIRENLayer(input_dim, hidden_dim, is_first=True, omega_0=omega_0))
        
        # Hidden layers
        for i in range(num_layers - 1):
            self.net.append(SIRENLayer(hidden_dim, hidden_dim, is_first=False, omega_0=omega_0))
        
        # Final layer
        self.final_layer = nn.Linear(hidden_dim, output_dim)
        nn.init.xavier_uniform_(self.final_layer.weight)
        
        self.activation = Sine(omega_0)
        
    def forward(self, x):
        for i, layer in enumerate(self.net):
            x = layer(x)
            x = self.activation(x)
        x = self.final_layer(x)
        return x
    
    def get_pulse_parameters(self, x):
        output = self.forward(x)
        amplitude = torch.sigmoid(output[:, :80])
        phase = torch.tanh(output[:, 80:]) * np.pi
        return amplitude, phase

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
