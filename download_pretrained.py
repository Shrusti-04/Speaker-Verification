"""
Download pretrained ECAPA-TDNN weights from HuggingFace
Uses direct download to avoid SpeechBrain dependency conflicts
"""

import torch
from pathlib import Path
from huggingface_hub import hf_hub_download


def download_pretrained_ecapa():
    """Download pretrained ECAPA-TDNN model from HuggingFace"""
    print("="*60)
    print("DOWNLOAD PRETRAINED ECAPA-TDNN")
    print("="*60)
    
    pretrained_dir = Path(__file__).parent / "pretrained"
    pretrained_dir.mkdir(exist_ok=True)
    
    output_path = pretrained_dir / "pretrained_ecapa.ckpt"
    
    if output_path.exists():
        print(f"✓ Pretrained model already exists at {output_path}")
        file_size = output_path.stat().st_size / (1024**2)
        print(f"  Size: {file_size:.1f} MB")
        return str(output_path)
    
    print("\n📥 Downloading pretrained ECAPA-TDNN from HuggingFace...")
    print("  Repository: speechbrain/spkrec-ecapa-voxceleb")
    print("  File: embedding_model.ckpt")
    
    try:
        # Download the embedding model checkpoint
        downloaded_file = hf_hub_download(
            repo_id="speechbrain/spkrec-ecapa-voxceleb",
            filename="embedding_model.ckpt",
            cache_dir=str(pretrained_dir / "cache")
        )
        
        print(f"✓ Downloaded to cache: {downloaded_file}")
        
        # Load and convert to our format
        print("\nConverting to compatible format...")
        checkpoint = torch.load(downloaded_file, map_location='cpu')
        
        # Save in simpler format
        torch.save(checkpoint, output_path)
        
        file_size = output_path.stat().st_size / (1024**2)
        print(f"✓ Saved pretrained weights to: {output_path}")
        print(f"  Size: {file_size:.1f} MB")
        
        return str(output_path)
        
    except Exception as e:
        print(f"\n❌ Error downloading pretrained model: {e}")
        print("\n💡 Alternative: Train from scratch using train_phase1.py")
        print("   Expected EER: 8-15% (vs <5% with pretrained)")
        return None


if __name__ == "__main__":
    download_pretrained_ecapa()
