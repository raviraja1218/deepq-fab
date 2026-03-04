"""
SIREN (Sinusoidal Representation Network) for QPINN
Architecture: Multi-layer perceptron with sine activation
"""

import torch
import torch.nn as nn
import numpy as np

class Sine(nn.Module):
    """Sine activation with frequency scaling"""
    def __init__(self, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
    
    def forward(self, x):
        return torch.sin(self.omega_0 * x)

class SIRENLayer(nn.Module):
    """Single SIREN layer with proper initialization"""
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights(is_first)
    
    def init_weights(self, is_first):
        with torch.no_grad():
            if is_first:
                # First layer: uniform distribution with scale 1/in_features
                bound = 1 / self.in_features
                self.linear.weight.uniform_(-bound, bound)
            else:
                # Subsequent layers: uniform with scale sqrt(6/in_features)/omega_0
                bound = np.sqrt(6 / self.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)
    
    def forward(self, x):
        return self.linear(x)

class QPINN_SIREN(nn.Module):
    """
    QPINN with SIREN architecture
    Input: 5 features (from Phase 1)
    Output: 160 values (80 time points × amplitude + phase)
    """
    def __init__(self, input_dim=5, hidden_dim=512, num_layers=4, output_dim=160, omega_0=30.0):
        super().__init__()
        
        self.omega_0 = omega_0
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
        # Input layer
        self.net = nn.ModuleList()
        self.net.append(SIRENLayer(input_dim, hidden_dim, is_first=True, omega_0=omega_0))
        
        # Hidden layers
        for i in range(num_layers - 1):
            self.net.append(SIRENLayer(hidden_dim, hidden_dim, is_first=False, omega_0=omega_0))
        
        # Final linear layer (no activation)
        self.final_layer = nn.Linear(hidden_dim, output_dim)
        
        # Initialize final layer with small weights
        nn.init.uniform_(self.final_layer.weight, -1e-4, 1e-4)
        nn.init.uniform_(self.final_layer.bias, -1e-4, 1e-4)
        
        # Store activation for logging
        self.activation = Sine(omega_0)
        
    def forward(self, x):
        """
        Forward pass
        x: input features (batch_size, input_dim)
        returns: pulse parameters (batch_size, output_dim)
        """
        for i, layer in enumerate(self.net):
            x = layer(x)
            x = self.activation(x)
        
        x = self.final_layer(x)
        return x
    
    def get_pulse_parameters(self, x):
        """
        Extract amplitude and phase from network output
        x: input features (batch_size, input_dim)
        returns: amplitude (batch_size, 80), phase (batch_size, 80)
        """
        output = self.forward(x)
        amplitude = torch.sigmoid(output[:, :80])  # Normalize to [0,1]
        phase = torch.tanh(output[:, 80:]) * np.pi  # Normalize to [-π, π]
        return amplitude, phase

# Model summary function
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test the model
    model = QPINN_SIREN()
    print(f"Model created with {count_parameters(model):,} parameters")
    
    # Test forward pass
    x = torch.randn(2, 5)  # Batch of 2, 5 features
    output = model(x)
    print(f"Output shape: {output.shape}")
    
    amp, phase = model.get_pulse_parameters(x)
    print(f"Amplitude shape: {amp.shape}, Phase shape: {phase.shape}")
    print(f"Amplitude range: [{amp.min():.3f}, {amp.max():.3f}]")
    print(f"Phase range: [{phase.min():.3f}, {phase.max():.3f}]")
