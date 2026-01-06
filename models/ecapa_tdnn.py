"""
ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation
Time Delay Neural Network for Speaker Verification

Based on: https://arxiv.org/abs/2005.07143
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block"""
    
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
    
    def forward(self, x):
        # x: [B, C, T]
        batch, channels, frames = x.size()
        
        # Global average pooling
        squeeze = x.mean(dim=2)  # [B, C]
        
        # Excitation
        excitation = F.relu(self.fc1(squeeze))
        excitation = torch.sigmoid(self.fc2(excitation))
        
        # Scale
        excitation = excitation.unsqueeze(2)  # [B, C, 1]
        return x * excitation


class Res2NetBlock(nn.Module):
    """Res2Net-style multi-scale block"""
    
    def __init__(self, channels, kernel_size, dilation, scale=8):
        super().__init__()
        self.scale = scale
        self.width = channels // scale
        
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
    
    def forward(self, x):
        # x: [B, C, T]
        batch, channels, frames = x.size()
        
        # Split into scales
        spx = torch.split(x, self.width, dim=1)
        
        outputs = []
        sp = spx[0]
        outputs.append(sp)
        
        for i, (conv, bn) in enumerate(zip(self.convs, self.bn)):
            if i == 0:
                sp = spx[i + 1]
            else:
                sp = sp + spx[i + 1]
            sp = F.relu(bn(conv(sp)))
            outputs.append(sp)
        
        return torch.cat(outputs, dim=1)


class SERes2NetBlock(nn.Module):
    """SE-Res2Net block: Res2Net + Squeeze-and-Excitation"""
    
    def __init__(self, in_channels, out_channels, kernel_size, dilation, scale=8, se_channels=128):
        super().__init__()
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        self.res2net = Res2NetBlock(out_channels, kernel_size, dilation, scale)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(out_channels)
        
        self.se = SEBlock(out_channels, reduction=out_channels // se_channels)
        
        # Residual connection
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.downsample = None
    
    def forward(self, x):
        identity = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.res2net(out)))
        out = self.bn3(self.conv3(out))
        out = self.se(out)
        
        if self.downsample is not None:
            identity = self.downsample(identity)
        
        out += identity
        out = F.relu(out)
        
        return out


class AttentiveStatisticsPooling(nn.Module):
    """Attentive Statistics Pooling"""
    
    def __init__(self, channels, attention_channels=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels, attention_channels, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(attention_channels),
            nn.Tanh(),
            nn.Conv1d(attention_channels, channels, kernel_size=1),
            nn.Softmax(dim=2)
        )
    
    def forward(self, x):
        # x: [B, C, T]
        # Compute attention weights
        attn_weights = self.attention(x)  # [B, C, T]
        
        # Weighted mean
        mean = torch.sum(x * attn_weights, dim=2)  # [B, C]
        
        # Weighted standard deviation
        residuals = x - mean.unsqueeze(2)
        std = torch.sqrt(torch.sum(attn_weights * residuals ** 2, dim=2) + 1e-5)
        
        # Concatenate mean and std
        pooled = torch.cat([mean, std], dim=1)  # [B, 2C]
        
        return pooled


class ECAPA_TDNN(nn.Module):
    """
    ECAPA-TDNN for speaker embedding extraction
    
    Args:
        input_size: Number of input features (e.g., 80 for FBANK)
        channels: List of channel sizes for SE-Res2Net blocks
        kernel_sizes: List of kernel sizes
        dilations: List of dilation rates
        attention_channels: Channels for attentive pooling
        se_channels: Channels for SE blocks
        lin_neurons: Final embedding dimension
    """
    
    def __init__(
        self,
        input_size=80,
        channels=[1024, 1024, 1024, 1024, 3072],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        se_channels=128,
        lin_neurons=192
    ):
        super().__init__()
        
        assert len(channels) == len(kernel_sizes) == len(dilations)
        
        self.input_size = input_size
        self.lin_neurons = lin_neurons
        
        # Input layer
        self.conv1 = nn.Conv1d(input_size, channels[0], kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(channels[0])
        
        # SE-Res2Net blocks
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.blocks.append(
                SERes2NetBlock(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    kernel_size=kernel_sizes[i + 1],
                    dilation=dilations[i + 1],
                    scale=8,
                    se_channels=se_channels
                )
            )
        
        # Multi-layer feature aggregation
        self.conv_agg = nn.Conv1d(
            sum(channels),  # Concatenate all layer outputs
            channels[-1],
            kernel_size=1
        )
        self.bn_agg = nn.BatchNorm1d(channels[-1])
        
        # Attentive statistics pooling
        self.asp = AttentiveStatisticsPooling(channels[-1], attention_channels)
        
        # Final embedding layer
        self.fc = nn.Linear(channels[-1] * 2, lin_neurons)
        self.bn_fc = nn.BatchNorm1d(lin_neurons)
        
    def forward(self, x, lengths=None):
        """
        Args:
            x: Input features [B, T, F] or [B, F, T]
            lengths: Actual sequence lengths [B] (optional, for masking)
        
        Returns:
            embeddings: Speaker embeddings [B, lin_neurons]
        """
        # Ensure input is [B, F, T]
        if x.dim() == 3 and x.size(2) == self.input_size:
            x = x.transpose(1, 2)
        
        # Input layer
        x = F.relu(self.bn1(self.conv1(x)))
        
        # Collect multi-layer features
        layer_outputs = [x]
        
        # SE-Res2Net blocks
        for block in self.blocks:
            x = block(x)
            layer_outputs.append(x)
        
        # Multi-layer feature aggregation
        x = torch.cat(layer_outputs, dim=1)
        x = F.relu(self.bn_agg(self.conv_agg(x)))
        
        # Attentive statistics pooling
        x = self.asp(x)
        
        # Final embedding
        x = self.bn_fc(self.fc(x))
        
        return x
    
    def extract_embedding(self, x, lengths=None):
        """Extract L2-normalized embeddings"""
        embeddings = self.forward(x, lengths)
        return F.normalize(embeddings, p=2, dim=1)


if __name__ == "__main__":
    # Test the model
    model = ECAPA_TDNN(
        input_size=80,
        channels=[1024, 1024, 1024, 1024, 3072],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        se_channels=128,
        lin_neurons=192
    )
    
    # Test input: [B=4, T=300, F=80]
    x = torch.randn(4, 300, 80)
    embeddings = model(x)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {embeddings.shape}")
    assert embeddings.shape == (4, 192)
    print("✓ ECAPA-TDNN test passed!")
