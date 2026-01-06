"""
Phase 3: ECAPA-TDNN with Self-Calibration (SC) + SimAM Enhancement
Adds parameter-free neuron-level attention before attentive pooling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.ecapa_tdnn_sc import ECAPA_TDNN_SC
from models.simam import SimAM


class ECAPA_TDNN_SC_SimAM(nn.Module):
    """
    ECAPA-TDNN with Self-Calibration + SimAM
    
    Architecture:
        Phase 1: ECAPA-TDNN baseline (Res2Net + SE)
        Phase 2: + Self-Calibration (channel-wise)
        Phase 3: + SimAM (neuron-level, before attentive pooling)
    
    Args:
        input_size: Input feature dimension (default: 80 for FBANK)
        channels: List of channel dimensions for each layer
        kernel_sizes: List of kernel sizes for each layer
        dilations: List of dilation rates for each layer
        attention_channels: Channels for attentive pooling
        se_channels: Channels for SE blocks
        sc_reduction: Channel reduction factor for SC blocks
        lin_neurons: Output embedding dimension (default: 192)
        simam_eps: SimAM epsilon for numerical stability (default: 1e-4)
    """
    
    def __init__(
        self,
        input_size=80,
        channels=[1024, 1024, 1024, 1024, 3072],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        se_channels=128,
        sc_reduction=4,
        lin_neurons=192,
        simam_eps=1e-4
    ):
        super(ECAPA_TDNN_SC_SimAM, self).__init__()
        
        # Load Phase 2 architecture (ECAPA-TDNN + SC)
        self.backbone = ECAPA_TDNN_SC(
            input_size=input_size,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            attention_channels=attention_channels,
            se_channels=se_channels,
            sc_reduction=sc_reduction,
            lin_neurons=lin_neurons
        )
        
        # Phase 3 enhancement: Add SimAM before attentive pooling
        # SimAM operates on feature maps before temporal aggregation
        self.simam = SimAM(eps=simam_eps)
        
        print(f"Phase 3: ECAPA-TDNN-SC-SimAM initialized")
        print(f"  SC reduction: {sc_reduction}")
        print(f"  SimAM epsilon: {simam_eps}")
        print(f"  SimAM parameters: 0 (parameter-free)")
    
    def forward(self, x, lengths=None):
        """
        Forward pass with SimAM enhancement
        
        Args:
            x: Input features [B, T, F] or [B, F, T]
            lengths: Optional sequence lengths
        
        Returns:
            Speaker embeddings [B, embedding_dim]
        """
        # Ensure input is [B, F, T]
        if x.dim() == 3 and x.size(2) == self.backbone.input_size:
            x = x.transpose(1, 2)
        
        # Input layer
        x = F.relu(self.backbone.bn1(self.backbone.conv1(x)))
        
        # Collect multi-layer features through SC blocks
        layer_outputs = [x]
        
        for block in self.backbone.blocks:
            x = block(x)
            layer_outputs.append(x)
        
        # Multi-layer feature aggregation
        x = torch.cat(layer_outputs, dim=1)
        x = F.relu(self.backbone.bn_agg(self.backbone.conv_agg(x)))
        
        # ===== Phase 3: Apply SimAM BEFORE attentive pooling =====
        x = self.simam(x)  # [B, C, T] - neuron-level attention
        
        # Attentive Statistical Pooling
        x = self.backbone.asp(x)  # [B, C*2]
        
        # Final embedding
        x = self.backbone.bn_fc(self.backbone.fc(x))  # [B, 192]
        
        return x
    
    def extract_embedding(self, x, lengths=None):
        """Extract L2-normalized embeddings"""
        embeddings = self.forward(x, lengths)
        return F.normalize(embeddings, p=2, dim=1)
    
    def load_phase2_checkpoint(self, checkpoint_path, strict=False):
        """
        Load Phase 2 checkpoint and initialize Phase 3 model
        
        Args:
            checkpoint_path: Path to Phase 2 best_model.pt
            strict: Whether to strictly match state dict keys
        
        Returns:
            Loaded checkpoint metadata
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Load Phase 2 weights into backbone
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Create new state dict with 'backbone.' prefix
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = f'backbone.{key}'
            new_state_dict[new_key] = value
        
        # Load with non-strict mode (SimAM is new, won't be in Phase 2)
        missing_keys, unexpected_keys = self.load_state_dict(new_state_dict, strict=False)
        
        print(f"\n✓ Loaded Phase 2 checkpoint from {checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
        print(f"  Val Acc: {checkpoint.get('val_acc', 'N/A'):.2f}%")
        print(f"  Missing keys: {len(missing_keys)} (SimAM is new, expected)")
        print(f"  Unexpected keys: {len(unexpected_keys)}")
        
        # Verify SimAM is not loaded (should be randomly initialized)
        simam_keys = [k for k in self.state_dict().keys() if 'simam' in k]
        print(f"  SimAM parameters: {len(simam_keys)} (randomly initialized)")
        
        return checkpoint


if __name__ == "__main__":
    """Test Phase 3 model"""
    print("="*60)
    print("Testing ECAPA-TDNN-SC-SimAM (Phase 3)")
    print("="*60)
    
    # Create Phase 3 model
    model = ECAPA_TDNN_SC_SimAM(
        input_size=80,
        channels=[1024, 1024, 1024, 1024, 3072],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        se_channels=128,
        sc_reduction=4,
        lin_neurons=192,
        simam_eps=1e-4
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    simam_params = sum(p.numel() for p in model.simam.parameters())
    
    print(f"\nModel Parameters:")
    print(f"  Total:     {total_params:,}")
    print(f"  Backbone:  {backbone_params:,} (Phase 2)")
    print(f"  SimAM:     {simam_params:,} (Phase 3, parameter-free)")
    
    # Test forward pass
    x = torch.randn(4, 300, 80)  # [B, T, F]
    embeddings = model(x)
    
    print(f"\nForward Pass:")
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {embeddings.shape}")
    assert embeddings.shape == (4, 192), "Output shape mismatch!"
    
    # Test embedding extraction
    normalized_emb = model.extract_embedding(x)
    norms = torch.norm(normalized_emb, p=2, dim=1)
    print(f"  Embedding norms: {norms.tolist()}")
    assert torch.allclose(norms, torch.ones(4), atol=1e-5), "L2 normalization failed!"
    
    print("\n" + "="*60)
    print("✓ Phase 3 model test PASSED!")
    print("="*60)
