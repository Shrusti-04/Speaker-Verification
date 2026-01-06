"""
Extract FBANK features from WAV files
Saves as .pt tensors for efficient loading during training
"""

import torch
import torchaudio
import soundfile as sf
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd


def extract_fbank(waveform, sample_rate, n_mels=80, win_length=200, hop_length=80, n_fft=512):
    """
    Extract log Mel-Filterbank features
    
    Args:
        waveform: Audio waveform [1, T] or [T]
        sample_rate: Sampling rate
        n_mels: Number of Mel bands
        win_length: Window length in samples
        hop_length: Hop length in samples
        n_fft: FFT size
    
    Returns:
        fbank: Log Mel-Filterbank features [T', n_mels]
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    
    # Mel spectrogram
    mel_spec_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=0,
        f_max=sample_rate // 2,
        window_fn=torch.hann_window
    )
    
    mel_spec = mel_spec_transform(waveform)  # [1, n_mels, T']
    
    # Log compression
    log_mel_spec = torch.log(mel_spec + 1e-6)
    
    # Transpose to [T', n_mels]
    fbank = log_mel_spec.squeeze(0).transpose(0, 1)
    
    return fbank


def process_audio_file(audio_path, sample_rate, n_mels, win_length, hop_length, n_fft):
    """Process a single audio file"""
    try:
        # Load audio using soundfile (more reliable on Windows)
        waveform, sr = sf.read(str(audio_path), dtype='float32')
        
        # Convert to torch tensor
        waveform = torch.from_numpy(waveform)
        
        # Ensure it's 2D [channels, samples]
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.T  # sf.read returns [samples, channels]
        
        # Resample if needed
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Extract FBANK
        fbank = extract_fbank(
            waveform,
            sample_rate,
            n_mels=n_mels,
            win_length=win_length,
            hop_length=hop_length,
            n_fft=n_fft
        )
        
        return fbank
    
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None


def extract_fbank_features(
    csv_path,
    output_dir,
    sample_rate=8000,
    n_mels=80,
    win_length=200,
    hop_length=80,
    n_fft=512
):
    """
    Extract FBANK features for all files in a CSV
    
    Args:
        csv_path: Path to CSV file with 'file_path' column
        output_dir: Directory to save .pt feature files
        sample_rate: Target sampling rate
        n_mels: Number of Mel bands
        win_length: Window length in samples
        hop_length: Hop length in samples
        n_fft: FFT size
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load CSV
    df = pd.read_csv(csv_path)
    
    print(f"Extracting FBANK features from {len(df)} files...")
    print(f"Output directory: {output_dir}")
    
    feature_records = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting FBANK"):
        audio_path = Path(row['file_path'])
        speaker_id = row['speaker_id']
        
        # Create output directory for this speaker
        speaker_dir = output_dir / row['split'] / str(speaker_id)
        speaker_dir.mkdir(parents=True, exist_ok=True)
        
        # Output path
        feature_filename = audio_path.stem + ".pt"
        feature_path = speaker_dir / feature_filename
        
        # Skip if already exists
        if feature_path.exists():
            feature_records.append({
                'file_path': str(feature_path),
                'speaker_id': speaker_id,
                'file_name': feature_filename,
                'split': row['split']
            })
            continue
        
        # Extract features
        fbank = process_audio_file(
            audio_path,
            sample_rate,
            n_mels,
            win_length,
            hop_length,
            n_fft
        )
        
        if fbank is not None:
            # Save as .pt
            torch.save(fbank, feature_path)
            
            feature_records.append({
                'file_path': str(feature_path),
                'speaker_id': speaker_id,
                'file_name': feature_filename,
                'split': row['split']
            })
    
    # Save updated CSV with feature paths
    feature_df = pd.DataFrame(feature_records)
    feature_csv_path = output_dir.parent / (csv_path.stem + "_features.csv")
    feature_df.to_csv(feature_csv_path, index=False)
    
    print(f"\n✓ Extracted {len(feature_df)} feature files")
    print(f"✓ Feature CSV saved to: {feature_csv_path}")
    
    return feature_csv_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    
    from config import (
        BASE_DIR, DATA_DIR, TRAIN_CSV, VALID_CSV, TEST_CSV,
        SAMPLE_RATE, N_MELS, WIN_LENGTH, HOP_LENGTH, N_FFT
    )
    
    # Output directory for features
    feature_dir = DATA_DIR / "features"
    
    # Extract features for all splits
    for csv_name, csv_path in [
        ("train", TRAIN_CSV),
        ("valid", VALID_CSV),
        ("test", TEST_CSV)
    ]:
        if csv_path.exists():
            print(f"\n{'='*60}")
            print(f"Processing {csv_name.upper()} split")
            print(f"{'='*60}")
            
            extract_fbank_features(
                csv_path=csv_path,
                output_dir=feature_dir,
                sample_rate=SAMPLE_RATE,
                n_mels=N_MELS,
                win_length=WIN_LENGTH,
                hop_length=HOP_LENGTH,
                n_fft=N_FFT
            )
        else:
            print(f"Warning: {csv_path} not found. Run prepare_csv.py first.")
