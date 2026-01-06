"""
Evaluation script for Phase 3: SimAM-Enhanced Speaker Verification
Extracts embeddings, generates trial pairs, computes metrics, and creates plots
"""

import torch
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
import pandas as pd
import itertools
import json

from models import ECAPA_TDNN_SC_SimAM
from data import SpeakerVerificationDataset, collate_fn_verification
from utils import compute_eer, compute_min_dcf, plot_eer_curve, plot_det_curve
import config


@torch.no_grad()
def extract_embeddings(model, dataloader, device):
    """
    Extract speaker embeddings for all utterances
    
    Args:
        model: Trained ECAPA-TDNN-SC-SimAM model
        dataloader: DataLoader for verification dataset
        device: Device to run on
    
    Returns:
        embeddings_dict: Dictionary {utt_id: embedding}
        metadata: List of metadata dicts
    """
    model.eval()
    
    embeddings_dict = {}
    metadata = []
    
    print("Extracting embeddings...")
    for batch in tqdm(dataloader):
        fbanks = batch['fbanks'].to(device)
        lengths = batch['lengths']
        
        # Extract embeddings
        embeddings = model.extract_embedding(fbanks, lengths)  # L2-normalized
        
        # Store embeddings
        for i, utt_id in enumerate(batch['utt_ids']):
            embeddings_dict[utt_id] = embeddings[i].cpu().numpy()
            
            metadata.append({
                'utt_id': utt_id,
                'speaker_id': batch['speaker_ids'][i],
                'file_name': batch['file_names'][i]
            })
    
    print(f"✓ Extracted {len(embeddings_dict)} embeddings")
    
    return embeddings_dict, metadata


def generate_verification_trials(metadata, n_same=None, n_diff=None):
    """
    Generate verification trials (pairs to compare)
    
    Args:
        metadata: List of utterance metadata
        n_same: Number of same-speaker pairs (None = all)
        n_diff: Number of different-speaker pairs (None = all)
    
    Returns:
        trials: List of (utt1, utt2, label) tuples
    """
    # Group by speaker
    speaker_to_utts = {}
    for item in metadata:
        speaker_id = item['speaker_id']
        utt_id = item['utt_id']
        
        if speaker_id not in speaker_to_utts:
            speaker_to_utts[speaker_id] = []
        speaker_to_utts[speaker_id].append(utt_id)
    
    trials = []
    
    # Generate same-speaker pairs (positive trials)
    print("Generating same-speaker trials...")
    same_pairs = []
    for speaker_id, utts in speaker_to_utts.items():
        if len(utts) < 2:
            continue
        # All pairs within same speaker
        for utt1, utt2 in itertools.combinations(utts, 2):
            same_pairs.append((utt1, utt2, 1))
    
    # Sample if needed
    if n_same is not None and len(same_pairs) > n_same:
        same_pairs = np.random.choice(same_pairs, n_same, replace=False).tolist()
    
    trials.extend(same_pairs)
    print(f"  Generated {len(same_pairs)} same-speaker pairs")
    
    # Generate different-speaker pairs (negative trials)
    print("Generating different-speaker trials...")
    diff_pairs = []
    speaker_ids = list(speaker_to_utts.keys())
    
    for spk1, spk2 in itertools.combinations(speaker_ids, 2):
        utts1 = speaker_to_utts[spk1]
        utts2 = speaker_to_utts[spk2]
        
        # Random pair from each speaker
        utt1 = np.random.choice(utts1)
        utt2 = np.random.choice(utts2)
        diff_pairs.append((utt1, utt2, 0))
    
    # Sample if needed
    if n_diff is not None and len(diff_pairs) > n_diff:
        diff_pairs = np.random.choice(diff_pairs, n_diff, replace=False).tolist()
    
    trials.extend(diff_pairs)
    print(f"  Generated {len(diff_pairs)} different-speaker pairs")
    
    print(f"✓ Total trials: {len(trials)}")
    
    return trials


def compute_cosine_scores(embeddings_dict, trials):
    """
    Compute cosine similarity scores for all trials
    
    Args:
        embeddings_dict: Dictionary of embeddings
        trials: List of (utt1, utt2, label) tuples
    
    Returns:
        scores: Cosine similarity scores
        labels: Ground truth labels
    """
    scores = []
    labels = []
    
    print("Computing cosine similarities...")
    for utt1, utt2, label in tqdm(trials):
        emb1 = embeddings_dict[utt1]
        emb2 = embeddings_dict[utt2]
        
        # Cosine similarity (embeddings are already L2-normalized)
        score = np.dot(emb1, emb2)
        
        scores.append(score)
        labels.append(label)
    
    return np.array(scores), np.array(labels)


def save_scores_and_labels(scores, labels, output_dir):
    """Save scores and labels to text files"""
    scores_path = output_dir / "scores.txt"
    labels_path = output_dir / "labels.txt"
    
    np.savetxt(scores_path, scores, fmt='%.6f')
    np.savetxt(labels_path, labels, fmt='%d')
    
    print(f"✓ Saved scores to {scores_path}")
    print(f"✓ Saved labels to {labels_path}")


def evaluate_test_set(model, test_csv, device, output_dir, embedding_dir, scores_dir, plots_dir):
    """
    Complete evaluation pipeline for test set
    
    Args:
        model: Trained ECAPA-TDNN-SC model
        test_csv: Path to test CSV file
        device: Device to run on
        output_dir: Directory to save results
        embedding_dir: Directory to save embeddings
        scores_dir: Directory to save scores
        plots_dir: Directory to save plots
    """
    output_dir = Path(output_dir)
    embedding_dir = Path(embedding_dir)
    scores_dir = Path(scores_dir)
    plots_dir = Path(plots_dir)
    
    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = SpeakerVerificationDataset(test_csv)
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn_verification
    )
    
    # Extract embeddings
    embeddings_dict, metadata = extract_embeddings(model, test_loader, device)
    
    # Save embeddings
    embeddings_path = embedding_dir / "test_embeddings.npz"
    np.savez(embeddings_path, **embeddings_dict)
    print(f"✓ Saved embeddings to {embeddings_path}")
    
    # Save metadata
    metadata_df = pd.DataFrame(metadata)
    metadata_path = embedding_dir / "test_metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)
    print(f"✓ Saved metadata to {metadata_path}")
    
    # Generate verification trials
    print("\n" + "="*60)
    print("GENERATING VERIFICATION TRIALS")
    print("="*60)
    trials = generate_verification_trials(metadata)
    
    # Compute scores
    print("\n" + "="*60)
    print("COMPUTING COSINE SIMILARITIES")
    print("="*60)
    scores, labels = compute_cosine_scores(embeddings_dict, trials)
    
    # Save scores and labels
    save_scores_and_labels(scores, labels, scores_dir)
    
    # Compute metrics
    print("\n" + "="*60)
    print("COMPUTING METRICS")
    print("="*60)
    
    eer, eer_threshold, far, frr, thresholds = compute_eer(scores, labels)
    min_dcf, min_dcf_threshold = compute_min_dcf(
        scores, labels,
        p_target=config.PTARGET,
        c_fa=config.CFA,
        c_miss=config.CMISS
    )
    
    print(f"\nResults:")
    print(f"  EER: {eer:.2f}%")
    print(f"  EER Threshold: {eer_threshold:.4f}")
    print(f"  minDCF: {min_dcf:.4f}")
    print(f"  minDCF Threshold: {min_dcf_threshold:.4f}")
    
    # Save metrics
    metrics = {
        'eer': float(eer),
        'eer_threshold': float(eer_threshold),
        'min_dcf': float(min_dcf),
        'min_dcf_threshold': float(min_dcf_threshold),
        'n_trials': len(trials),
        'n_genuine': int(np.sum(labels == 1)),
        'n_impostor': int(np.sum(labels == 0))
    }
    
    metrics_path = output_dir / "metrics.txt"
    with open(metrics_path, 'w') as f:
        f.write("Phase 3: SimAM-Enhanced ECAPA-TDNN\n")
        f.write("="*50 + "\n\n")
        f.write(f"EER: {eer:.2f}%\n")
        f.write(f"EER Threshold: {eer_threshold:.4f}\n")
        f.write(f"minDCF (Ptarget={config.PTARGET}): {min_dcf:.4f}\n")
        f.write(f"minDCF Threshold: {min_dcf_threshold:.4f}\n")
        f.write(f"\nNumber of trials: {len(trials)}\n")
        f.write(f"  Genuine pairs: {np.sum(labels == 1)}\n")
        f.write(f"  Impostor pairs: {np.sum(labels == 0)}\n")
    
    print(f"✓ Saved metrics to {metrics_path}")
    
    # Save as JSON too
    metrics_json_path = output_dir / "metrics.json"
    with open(metrics_json_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Plot EER curve
    print("\n" + "="*60)
    print("GENERATING PLOTS")
    print("="*60)
    
    plot_eer_curve(
        scores, labels,
        plots_dir / "eer_curve.png",
        title="EER Curve - Phase 3 SimAM-Enhanced"
    )
    
    # Plot DET curve
    plot_det_curve(
        scores, labels,
        plots_dir / "det_curve.png",
        title="DET Curve - Phase 3 SimAM-Enhanced"
    )
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED")
    print("="*60)
    print(f"Results saved to: {output_dir}")
    print(f"  Embeddings: {embedding_dir}")
    print(f"  Scores: {scores_dir}")
    print(f"  Plots: {plots_dir}")
    print(f"  Metrics: {metrics_path}")
    
    return metrics


def compare_all_phases(phase3_metrics):
    """
    Compare Phase 3 results with Phase 1 and Phase 2
    
    Args:
        phase3_metrics: Dictionary of Phase 3 metrics
    """
    # Load Phase 1 metrics
    phase1_metrics_path = config.BASE_DIR / "phase1_results" / "metrics.json"
    
    # Load Phase 2 metrics
    phase2_metrics_path = config.PHASE2_OUTPUT_DIR / "metrics.json"
    
    phases = {}
    
    if phase1_metrics_path.exists():
        with open(phase1_metrics_path, 'r') as f:
            phases['phase1'] = json.load(f)
    
    if phase2_metrics_path.exists():
        with open(phase2_metrics_path, 'r') as f:
            phases['phase2'] = json.load(f)
    
    phases['phase3'] = phase3_metrics
    
    if len(phases) < 2:
        print("\n⚠️  Previous phase metrics not found for comparison")
        return
    
    print("\n" + "="*80)
    print("PHASE COMPARISON (ALL PHASES)")
    print("="*80)
    
    print(f"\n{'Metric':<20} | {'Phase 1':<12} | {'Phase 2':<12} | {'Phase 3':<12} | {'Total Δ':<12}")
    print("-" * 80)
    
    # EER comparison
    eer1 = phases.get('phase1', {}).get('eer', None)
    eer2 = phases.get('phase2', {}).get('eer', None)
    eer3 = phase3_metrics['eer']
    
    eer_row = f"{'EER (%)':<20} |"
    if eer1 is not None:
        eer_row += f" {eer1:>11.2f}% |"
    else:
        eer_row += f" {'N/A':>12} |"
    
    if eer2 is not None:
        eer_row += f" {eer2:>11.2f}% |"
    else:
        eer_row += f" {'N/A':>12} |"
    
    eer_row += f" {eer3:>11.2f}% |"
    
    if eer1 is not None:
        total_diff = eer1 - eer3
        sign = "↓" if total_diff > 0 else "↑"
        eer_row += f" {sign} {abs(total_diff):>8.2f}%"
    else:
        eer_row += f" {'N/A':>12}"
    
    print(eer_row)
    
    # minDCF comparison
    dcf1 = phases.get('phase1', {}).get('min_dcf', None)
    dcf2 = phases.get('phase2', {}).get('min_dcf', None)
    dcf3 = phase3_metrics['min_dcf']
    
    dcf_row = f"{'minDCF':<20} |"
    if dcf1 is not None:
        dcf_row += f" {dcf1:>12.4f} |"
    else:
        dcf_row += f" {'N/A':>12} |"
    
    if dcf2 is not None:
        dcf_row += f" {dcf2:>12.4f} |"
    else:
        dcf_row += f" {'N/A':>12} |"
    
    dcf_row += f" {dcf3:>12.4f} |"
    
    if dcf1 is not None:
        total_diff = dcf1 - dcf3
        sign = "↓" if total_diff > 0 else "↑"
        dcf_row += f" {sign} {abs(total_diff):>9.4f}"
    else:
        dcf_row += f" {'N/A':>12}"
    
    print(dcf_row)
    
    print("\n" + "="*80)
    
    # Summary
    if eer1 is not None:
        total_eer_improvement = eer1 - eer3
        relative_improvement = (total_eer_improvement / eer1) * 100
        
        if total_eer_improvement > 0:
            print(f"✓ Phase 3 achieved {total_eer_improvement:.2f}% absolute EER reduction from Phase 1")
            print(f"  ({relative_improvement:.1f}% relative improvement)")
        
        if eer2 is not None:
            phase2_to_3 = eer2 - eer3
            if phase2_to_3 > 0:
                print(f"✓ Phase 3 achieved {phase2_to_3:.2f}% EER reduction from Phase 2")
            elif phase2_to_3 < -0.1:
                print(f"⚠️  Phase 3 EER is {abs(phase2_to_3):.2f}% higher than Phase 2")
            else:
                print(f"≈ Phase 3 EER is similar to Phase 2 ({abs(phase2_to_3):.2f}% difference)")
    
    # Save comparison
    comparison_path = config.PHASE3_OUTPUT_DIR / "phase_comparison.json"
    comparison = {
        'phases': phases,
        'summary': {
            'total_eer_improvement': float(eer1 - eer3) if eer1 else None,
            'phase2_to_phase3_eer': float(eer2 - eer3) if eer2 else None,
            'total_dcf_improvement': float(dcf1 - dcf3) if dcf1 else None,
            'phase2_to_phase3_dcf': float(dcf2 - dcf3) if dcf2 else None
        }
    }
    
    with open(comparison_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\n✓ Saved comparison to {comparison_path}")


def main():
    """Main evaluation function"""
    print("="*60)
    print("PHASE 3 EVALUATION: SIMAM-ENHANCED SPEAKER VERIFICATION")
    print("="*60)
    
    # Check for best model
    best_model_path = config.PHASE3_CHECKPOINT_DIR / "best_model.pt"
    
    if not best_model_path.exists():
        print(f"\n⚠️  ERROR: Best model not found at {best_model_path}")
        print("Please run Phase 3 training first:")
        print("  python train_phase3_simam.py")
        return
    
    # Check for test CSV
    test_csv = config.DATA_DIR / "test_features.csv"
    
    if not test_csv.exists():
        print(f"\n⚠️  ERROR: {test_csv} not found!")
        print("Please ensure test features are extracted.")
        return
    
    # Load model
    print("\nLoading SimAM-enhanced model...")
    model = ECAPA_TDNN_SC_SimAM(
        input_size=config.N_MELS,
        lin_neurons=config.EMBEDDING_DIM,
        channels=config.CHANNELS,
        attention_channels=config.ATTENTION_CHANNELS,
        se_channels=config.SE_CHANNELS,
        sc_reduction=config.SC_REDUCTION,
        simam_eps=config.SIMAM_EPS
    )
    
    # Load checkpoint
    checkpoint = torch.load(best_model_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)
    
    print(f"✓ Loaded model from epoch {checkpoint.get('epoch', 'N/A')}")
    print(f"  Validation loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    print(f"  Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%")
    
    # Create output directories
    config.PHASE3_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.PHASE3_EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
    config.PHASE3_SCORES_DIR.mkdir(parents=True, exist_ok=True)
    config.PHASE3_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Run evaluation
    metrics = evaluate_test_set(
        model, test_csv, config.DEVICE,
        config.PHASE3_OUTPUT_DIR,
        config.PHASE3_EMBEDDING_DIR,
        config.PHASE3_SCORES_DIR,
        config.PHASE3_PLOTS_DIR
    )
    
    # Compare with all previous phases
    compare_all_phases(metrics)


if __name__ == "__main__":
    main()
