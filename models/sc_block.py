"""
Self-Calibration (SC) Block for Phase 2

Self-Calibration splits feature channels into two paths:
- Main path (X1): preserves detailed local information
- Context path (X2): extracts global contextual information

The context path generates calibration weights that recalibrate
the main path, improving feature discriminability.

Reference: Liu et al., "Improving Convolutional Networks with Self-Calibrated Convolutions"
Adapted for speaker verification with ECAPA-TDNN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCBlock(nn.Module):
    """
    Self-Calibration block for channel-wise feature recalibration
    
    Args:
        channels: Number of input/output channels
        reduction: Channel reduction factor for context extraction (default: 4)
        kernel_size: Kernel size for convolutional layers (default: 3)
        dilation: Dilation rate (default: 1)
    """
    
    def __init__(self, channels, reduction=4, kernel_size=3, dilation=1):
        super().__init__()
        
        self.channels = channels
        self.split_channels = channels // 2
        
        # Main path - identity for now (can add lightweight conv if needed)
        # Context extraction path
        self.context_conv = nn.Sequential(
            nn.Conv1d(
                self.split_channels,
                self.split_channels // reduction,
                kernel_size=1
            ),
            nn.BatchNorm1d(self.split_channels // reduction),
            nn.ReLU(inplace=True)
        )
        
        # Calibration weight generation
        self.calibration = nn.Sequential(
            nn.Conv1d(
                self.split_channels // reduction,
                self.split_channels,
                kernel_size=1
            ),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Forward pass of SC block
        
        Args:
            x: Input tensor [B, C, T]
            
        Returns:
            out: Calibrated output [B, C, T]
        """
        batch, channels, frames = x.size()
        
        # Split channels into two paths
        x1, x2 = torch.split(x, self.split_channels, dim=1)
        
        # Context extraction on second path
        context = self.context_conv(x2)  # [B, C//(2*reduction), T]
        
        # Global context pooling
        context_global = torch.mean(context, dim=2, keepdim=True)  # [B, C//(2*reduction), 1]
        
        # Generate calibration weights
        weights = self.calibration(context_global)  # [B, C//2, 1]
        
        # Recalibrate main path
        x1_calibrated = x1 * weights  # [B, C//2, T]
        
        # Merge paths
        out = torch.cat([x1_calibrated, x2], dim=1)  # [B, C, T]
        
        return out


class SCRes2NetBlock(nn.Module):
    """
    SC-enhanced Res2Net-style multi-scale block
    
    Replaces standard Res2Net with Self-Calibration for better
    channel-wise feature representation.
    
    Args:
        channels: Number of channels
        kernel_size: Convolution kernel size
        dilation: Dilation rate
        scale: Number of sub-features (Res2Net scale parameter)
        reduction: SC reduction factor
    """
    
    def __init__(self, channels, kernel_size, dilation, scale=8, reduction=4):
        super().__init__()
        
        self.scale = scale
        self.width = channels // scale
        
        # Multi-scale convolutions (Res2Net style)
        self.convs = nn.ModuleList([
            nn.Conv1d(
                self.width,
                self.width,
                kernel_size,
                padding=dilation * (kernel_size - 1) // 2,
                dilation=dilation
            )
            for _ in range(scale - 1)
        ])
        
        self.bn = nn.ModuleList([
            nn.BatchNorm1d(self.width)
            for _ in range(scale - 1)
        ])
        
        # Self-Calibration for channel recalibration
        self.sc = SCBlock(channels, reduction=reduction)
    
    def forward(self, x):
        """
        Forward pass with Res2Net multi-scale and SC calibration
        
        Args:
            x: Input tensor [B, C, T]
            
        Returns:
            out: SC-calibrated output [B, C, T]
        """
        batch, channels, frames = x.size()
        
        # Split into scales
        spx = torch.split(x, self.width, dim=1)
        
        outputs = []
        sp = spx[0]
        outputs.append(sp)
        
        # Res2Net hierarchical feature extraction
        for i, (conv, bn) in enumerate(zip(self.convs, self.bn)):
            if i == 0:
                sp = spx[i + 1]
            else:
                sp = sp + spx[i + 1]
            sp = F.relu(bn(conv(sp)))
            outputs.append(sp)
        
        # Concatenate multi-scale features
        out = torch.cat(outputs, dim=1)
        
        # Apply Self-Calibration
        out = self.sc(out)
        
        return out


if __name__ == "__main__":
    # Test SC block
    print("Testing SC Block...")
    sc = SCBlock(channels=1024, reduction=4)
    x = torch.randn(4, 1024, 300)  # [B, C, T]
    out = sc(x)
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    print(f"✓ SC Block: Input {x.shape} → Output {out.shape}")
    
    # Test SCRes2Net block
    print("\nTesting SCRes2Net Block...")
    scres = SCRes2NetBlock(channels=1024, kernel_size=3, dilation=2, scale=8, reduction=4)
    out = scres(x)
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    print(f"✓ SCRes2Net Block: Input {x.shape} → Output {out.shape}")
    
    # Count parameters
    sc_params = sum(p.numel() for p in sc.parameters())
    scres_params = sum(p.numel() for p in scres.parameters())
    print(f"\n✓ SC Block parameters: {sc_params:,}")
    print(f"✓ SCRes2Net Block parameters: {scres_params:,}")
    
    print("\n✓ All SC block tests passed!")
