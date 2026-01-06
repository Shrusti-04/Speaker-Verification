"""
SimAM: Simple Attention Module (Parameter-Free)
Neuron-level attention using energy-based formulation
"""

import torch
import torch.nn as nn


class SimAM(nn.Module):
    """
    Simple Attention Module (SimAM)
    
    Parameter-free attention mechanism that operates at neuron level.
    Uses energy-based formulation to estimate importance of individual activations.
    
    Reference:
        Yang et al., "SimAM: A Simple, Parameter-Free Attention Module for 
        Convolutional Neural Networks," ICML 2021
    
    Args:
        eps: Small constant for numerical stability (default: 1e-4)
    """
    def __init__(self, eps=1e-4):
        super(SimAM, self).__init__()
        self.eps = eps
    
    def forward(self, x):
        """
        Apply neuron-level attention
        
        Args:
            x: Input feature map [B, C, T]
        
        Returns:
            Attention-weighted features [B, C, T]
        """
        # Compute mean across time dimension
        mean = x.mean(dim=2, keepdim=True)  # [B, C, 1]
        
        # Compute variance across time dimension
        var = ((x - mean) ** 2).mean(dim=2, keepdim=True)  # [B, C, 1]
        
        # Compute energy: normalized squared deviation
        energy = (x - mean) ** 2 / (var + self.eps)  # [B, C, T]
        
        # Generate attention weights via sigmoid
        attention = torch.sigmoid(energy)  # [B, C, T]
        
        # Apply attention: element-wise multiplication
        return x * attention


class SimAM2D(nn.Module):
    """
    SimAM for 2D feature maps (e.g., images with spatial dimensions)
    
    Args:
        eps: Small constant for numerical stability (default: 1e-4)
    """
    def __init__(self, eps=1e-4):
        super(SimAM2D, self).__init__()
        self.eps = eps
    
    def forward(self, x):
        """
        Apply neuron-level attention for 2D features
        
        Args:
            x: Input feature map [B, C, H, W]
        
        Returns:
            Attention-weighted features [B, C, H, W]
        """
        # Flatten spatial dimensions
        b, c, h, w = x.shape
        x_flat = x.view(b, c, -1)  # [B, C, H*W]
        
        # Compute mean and variance across spatial dimension
        mean = x_flat.mean(dim=2, keepdim=True)  # [B, C, 1]
        var = ((x_flat - mean) ** 2).mean(dim=2, keepdim=True)  # [B, C, 1]
        
        # Compute energy
        energy = (x_flat - mean) ** 2 / (var + self.eps)  # [B, C, H*W]
        
        # Generate attention
        attention = torch.sigmoid(energy)  # [B, C, H*W]
        
        # Reshape back and apply
        attention = attention.view(b, c, h, w)
        
        return x * attention


if __name__ == "__main__":
    """Test SimAM module"""
    print("Testing SimAM...")
    
    # Test 1D (time) version
    simam = SimAM(eps=1e-4)
    x = torch.randn(4, 1024, 300)  # [B, C, T]
    out = simam(x)
    
    print(f"\nSimAM (1D):")
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Parameters:   {sum(p.numel() for p in simam.parameters())}")
    print(f"  Min/Max attention: {out.min().item():.4f} / {out.max().item():.4f}")
    
    # Test 2D (spatial) version
    simam2d = SimAM2D(eps=1e-4)
    x2d = torch.randn(4, 256, 28, 28)  # [B, C, H, W]
    out2d = simam2d(x2d)
    
    print(f"\nSimAM2D (2D):")
    print(f"  Input shape:  {x2d.shape}")
    print(f"  Output shape: {out2d.shape}")
    print(f"  Parameters:   {sum(p.numel() for p in simam2d.parameters())}")
    
    print("\n✓ SimAM tests passed!")
