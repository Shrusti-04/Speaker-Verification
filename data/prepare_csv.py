"""
Prepare CSV files for train/val/test splits
Maps WAV files to speaker labels and creates CSV manifests
"""

import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm


def prepare_csv_files(
    data_dir,
    split_info_path,
    output_dir,
    feature_ext=".wav"
):
    """
    Create train.csv, valid.csv, test.csv from the speaker split
    
    Args:
        data_dir: Path to data_speaker_split directory
        split_info_path: Path to split_info.json
        output_dir: Directory to save CSV files
        feature_ext: File extension to look for (.wav or .pt)
    
    Returns:
        Dictionary with paths to created CSV files
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load split info
    with open(split_info_path, 'r') as f:
        split_info = json.load(f)
    
    csv_paths = {}
    
    for split_name in ['train', 'val', 'test']:
        print(f"\n{'='*60}")
        print(f"Processing {split_name.upper()} split")
        print(f"{'='*60}")
        
        speaker_ids = split_info['splits'][split_name]['speaker_ids']
        split_dir = data_dir / split_name
        
        records = []
        
        for speaker_id in tqdm(speaker_ids, desc=f"Scanning {split_name}"):
            speaker_dir = split_dir / str(speaker_id)
            
            if not speaker_dir.exists():
                print(f"Warning: {speaker_dir} does not exist")
                continue
            
            # Find all files with the specified extension
            files = sorted(speaker_dir.glob(f"*{feature_ext}"))
            
            for file_path in files:
                records.append({
                    'file_path': str(file_path),
                    'speaker_id': speaker_id,
                    'file_name': file_path.name,
                    'split': split_name
                })
        
        # Create DataFrame
        df = pd.DataFrame(records)
        
        # Save to CSV
        csv_filename = f"{split_name if split_name != 'val' else 'valid'}.csv"
        csv_path = output_dir / csv_filename
        df.to_csv(csv_path, index=False)
        
        csv_paths[split_name] = csv_path
        
        print(f"✓ Created {csv_path}")
        print(f"  - {len(df)} files")
        print(f"  - {df['speaker_id'].nunique()} unique speakers")
    
    return csv_paths


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    
    from config import DATA_DIR, BASE_DIR
    
    split_info_path = DATA_DIR / "split_info.json"
    
    # Prepare CSV files for WAV files
    print("Creating CSV files for WAV audio files...")
    csv_paths = prepare_csv_files(
        data_dir=DATA_DIR,
        split_info_path=split_info_path,
        output_dir=BASE_DIR,
        feature_ext=".wav"
    )
    
    print("\n" + "="*60)
    print("CSV FILES CREATED SUCCESSFULLY")
    print("="*60)
    for split_name, path in csv_paths.items():
        print(f"{split_name}: {path}")
