"""
Dataset classes for speaker verification training and evaluation
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
import random


class SpeakerDataset(Dataset):
    """
    Dataset for speaker identification/verification training
    Loads pre-extracted FBANK features (.pt files)
    """
    
    def __init__(self, csv_path, augment=False):
        """
        Args:
            csv_path: Path to CSV file with columns: file_path, speaker_id
            augment: Whether to apply data augmentation
        """
        self.df = pd.read_csv(csv_path)
        self.augment = augment
        
        # Create speaker ID to label mapping
        unique_speakers = sorted(self.df['speaker_id'].unique())
        self.speaker_to_label = {spk: idx for idx, spk in enumerate(unique_speakers)}
        self.label_to_speaker = {idx: spk for spk, idx in self.speaker_to_label.items()}
        
        self.n_classes = len(unique_speakers)
        
        print(f"Dataset loaded: {len(self.df)} utterances, {self.n_classes} speakers")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load FBANK features
        fbank = torch.load(row['file_path'])  # [T, n_mels]
        
        # Get speaker label
        speaker_id = row['speaker_id']
        label = self.speaker_to_label[speaker_id]
        
        # Apply augmentation if enabled
        if self.augment:
            fbank = self._augment(fbank)
        
        return fbank, label
    
    def _augment(self, fbank):
        """Simple augmentation: random time masking"""
        if random.random() < 0.5:
            # Time masking
            T = fbank.size(0)
            mask_len = random.randint(1, min(20, T // 10))
            mask_start = random.randint(0, T - mask_len)
            fbank[mask_start:mask_start + mask_len, :] = 0
        
        return fbank


def collate_fn_pad(batch):
    """
    Collate function to handle variable-length sequences
    Pads sequences to the longest in the batch
    
    Args:
        batch: List of (fbank, label) tuples
    
    Returns:
        fbanks_padded: Padded features [B, T_max, n_mels]
        labels: Speaker labels [B]
        lengths: Original sequence lengths [B]
    """
    fbanks, labels = zip(*batch)
    
    # Get lengths
    lengths = torch.LongTensor([f.size(0) for f in fbanks])
    
    # Get max length
    max_len = lengths.max().item()
    n_mels = fbanks[0].size(1)
    batch_size = len(fbanks)
    
    # Create padded tensor
    fbanks_padded = torch.zeros(batch_size, max_len, n_mels)
    
    # Fill in the data
    for i, fbank in enumerate(fbanks):
        length = fbank.size(0)
        fbanks_padded[i, :length, :] = fbank
    
    # Convert labels to tensor
    labels = torch.LongTensor(labels)
    
    return fbanks_padded, labels, lengths


class SpeakerVerificationDataset(Dataset):
    """
    Dataset for speaker verification evaluation
    Returns individual utterances with metadata
    """
    
    def __init__(self, csv_path):
        """
        Args:
            csv_path: Path to CSV file with columns: file_path, speaker_id, file_name
        """
        self.df = pd.read_csv(csv_path)
        print(f"Verification dataset: {len(self.df)} utterances")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load FBANK features
        fbank = torch.load(row['file_path'])  # [T, n_mels]
        
        # Get metadata
        speaker_id = row['speaker_id']
        file_name = row['file_name']
        
        return {
            'fbank': fbank,
            'speaker_id': speaker_id,
            'file_name': file_name,
            'utt_id': f"{speaker_id}_{Path(file_name).stem}"
        }


def collate_fn_verification(batch):
    """
    Collate function for verification dataset
    
    Args:
        batch: List of dictionaries
    
    Returns:
        Dictionary with batched data
    """
    fbanks = [item['fbank'] for item in batch]
    
    # Get lengths
    lengths = torch.LongTensor([f.size(0) for f in fbanks])
    
    # Pad sequences
    max_len = lengths.max().item()
    n_mels = fbanks[0].size(1)
    batch_size = len(fbanks)
    
    fbanks_padded = torch.zeros(batch_size, max_len, n_mels)
    for i, fbank in enumerate(fbanks):
        length = fbank.size(0)
        fbanks_padded[i, :length, :] = fbank
    
    return {
        'fbanks': fbanks_padded,
        'lengths': lengths,
        'speaker_ids': [item['speaker_id'] for item in batch],
        'file_names': [item['file_name'] for item in batch],
        'utt_ids': [item['utt_id'] for item in batch]
    }


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    
    from config import BASE_DIR
    
    # Test with feature CSV if it exists
    train_csv = BASE_DIR / "train_features.csv"
    
    if train_csv.exists():
        print("Testing SpeakerDataset...")
        dataset = SpeakerDataset(train_csv, augment=True)
        
        # Test single item
        fbank, label = dataset[0]
        print(f"Feature shape: {fbank.shape}")
        print(f"Label: {label}")
        
        # Test collate function
        from torch.utils.data import DataLoader
        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            collate_fn=collate_fn_pad
        )
        
        fbanks, labels, lengths = next(iter(loader))
        print(f"\nBatch features shape: {fbanks.shape}")
        print(f"Batch labels shape: {labels.shape}")
        print(f"Batch lengths: {lengths}")
        
        print("\n✓ Dataset test passed!")
    else:
        print(f"Feature CSV not found at {train_csv}")
        print("Run prepare_csv.py and prepare_features.py first")
