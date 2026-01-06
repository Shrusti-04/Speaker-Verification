"""
Phase 3 Training Script: SimAM Enhancement (Lightweight Fine-tuning)

Loads Phase 2 checkpoint (SC-enhanced) and adds SimAM before attentive pooling.
Single-stage lightweight fine-tuning: 5-8 epochs with low LR.

Phase 3 Objectives:
- Add parameter-free neuron-level attention (SimAM)
- Further improve speaker discriminability
- Achieve lower EER than Phase 2 baseline
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json
import time
import sys

# Check if config exists
config_path = Path('config_colab_phase3.py')
if not config_path.exists():
    print("="*60)
    print("⚠️  CONFIG FILE NOT FOUND")
    print("="*60)
    print("\nLooking for: config_colab_phase3.py")
    print("\nIf running in Colab:")
    print("  - Make sure you uploaded config_colab_phase3.py to /content/project/")
    print("  - Run: import sys; sys.path.insert(0, '/content/project')")
    print("\nIf running locally:")
    print("  - Use config.py instead (edit script to import config)")
    sys.exit(1)

try:
    import config_colab_phase3 as config
except ImportError:
    import config

from models import ECAPA_TDNN_SC_SimAM, AAMSoftmaxLoss
from data import SpeakerDataset
from utils import compute_eer, compute_min_dcf


def collate_fn_pad(batch):
    """
    Collate function to pad variable-length sequences in a batch.
    Args:
        batch: List of tuples (fbank, label)
    Returns:
        fbanks: Padded tensor [batch, max_len, n_mels]
        labels: Speaker labels [batch]
        lengths: Original lengths [batch]
    """
    fbanks, labels = zip(*batch)
    
    # Get lengths from fbank dimensions
    lengths = [fbank.shape[0] for fbank in fbanks]
    max_len = max(lengths)
    n_mels = fbanks[0].shape[1]
    batch_size = len(fbanks)
    
    # Create padded tensor
    padded_fbanks = torch.zeros(batch_size, max_len, n_mels)
    
    # Fill with actual data
    for i, (fbank, length) in enumerate(zip(fbanks, lengths)):
        padded_fbanks[i, :length, :] = fbank
    
    return padded_fbanks, torch.tensor(labels), torch.tensor(lengths)


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_phase2_checkpoint(model, phase2_ckpt_path):
    """
    Load Phase 2 checkpoint into Phase 3 model
    
    Args:
        model: ECAPA_TDNN_SC_SimAM instance
        phase2_ckpt_path: Path to Phase 2 best_model.pt
        
    Returns:
        checkpoint metadata
    """
    print(f"\n{'='*60}")
    print("LOADING PHASE 2 CHECKPOINT")
    print(f"{'='*60}")
    
    if not phase2_ckpt_path.exists():
        raise FileNotFoundError(
            f"Phase 2 checkpoint not found at {phase2_ckpt_path}\n"
            "Please ensure Phase 2 training is complete."
        )
    
    checkpoint = model.load_phase2_checkpoint(phase2_ckpt_path)
    
    return checkpoint


def train_epoch(model, dataloader, loss_fn, optimizer, device, epoch, log_interval=10):
    """Train for one epoch"""
    model.train()
    
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, (fbanks, labels, lengths) in enumerate(pbar):
        fbanks = fbanks.to(device)
        labels = labels.to(device)
        
        # Forward pass
        embeddings = model(fbanks, lengths)
        loss = loss_fn(embeddings, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
        
        optimizer.step()
        
        # Statistics (get predictions for accuracy)
        preds, _ = loss_fn.predict(embeddings)
        running_loss += loss.item() * fbanks.size(0)
        running_corrects += torch.sum(preds == labels.data)
        total_samples += fbanks.size(0)
        
        # Update progress bar
        if (batch_idx + 1) % log_interval == 0:
            avg_loss = running_loss / total_samples
            avg_acc = (running_corrects.double() / total_samples) * 100
            pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{avg_acc:.2f}%'})
    
    epoch_loss = running_loss / total_samples
    epoch_acc = (running_corrects.double() / total_samples) * 100
    
    return epoch_loss, epoch_acc.item()


@torch.no_grad()
def validate(model, dataloader, loss_fn, device):
    """Validate the model"""
    model.eval()
    
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    
    for fbanks, labels, lengths in tqdm(dataloader, desc="Validating"):
        fbanks = fbanks.to(device)
        labels = labels.to(device)
        
        # Forward pass
        embeddings = model(fbanks, lengths)
        loss = loss_fn(embeddings, labels)
        
        # Get predictions for statistics
        preds, _ = loss_fn.predict(embeddings)
        # Statistics
        running_loss += loss.item() * fbanks.size(0)
        running_corrects += torch.sum(preds == labels.data)
        total_samples += fbanks.size(0)
    
    epoch_loss = running_loss / total_samples
    epoch_acc = (running_corrects.double() / total_samples) * 100
    
    return epoch_loss, epoch_acc.item()


def train_phase3(
    model, 
    train_loader, 
    val_loader, 
    loss_fn, 
    optimizer, 
    scheduler, 
    device,
    num_epochs,
    checkpoint_dir,
    log_dir,
    patience=5
):
    """
    Phase 3: Lightweight SimAM fine-tuning
    
    Args:
        model: ECAPA_TDNN_SC_SimAM model
        train_loader: Training data loader
        val_loader: Validation data loader
        loss_fn: AAMSoftmaxLoss
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        num_epochs: Number of epochs (5-8)
        checkpoint_dir: Directory to save checkpoints
        log_dir: Directory for tensorboard logs
        patience: Early stopping patience
    """
    print(f"\n{'='*60}")
    print("PHASE 3: SIMAM FINE-TUNING")
    print(f"{'='*60}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Learning rate: {optimizer.param_groups[0]['lr']}")
    print(f"  Batch size: {train_loader.batch_size}")
    print(f"  Patience: {patience}")
    print(f"  Device: {device}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {total_params:,}")
    
    # Tensorboard writer
    writer = SummaryWriter(log_dir)
    
    # Training state
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    start_time = time.time()
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*60}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, loss_fn, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, loss_fn, device)
        
        # Scheduler step
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log to tensorboard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('Learning Rate', current_lr, epoch)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch summary
        print(f"\nEpoch {epoch}/{num_epochs} Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  Learning Rate: {current_lr:.2e}")
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            
            # Save best model
            checkpoint_path = checkpoint_dir / "best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'best_val_loss': best_val_loss
            }, checkpoint_path)
            
            print(f"  ✓ Best model saved (val_loss: {val_loss:.4f})")
        else:
            epochs_without_improvement += 1
            print(f"  No improvement for {epochs_without_improvement} epoch(s)")
        
        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"\n⚠️  Early stopping triggered after {patience} epochs without improvement")
            break
    
    # Training complete
    elapsed_time = time.time() - start_time
    print(f"\n{'='*60}")
    print("PHASE 3 TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"  Total time: {elapsed_time/60:.1f} minutes")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"  Final epoch: {epoch}/{num_epochs}")
    
    # Save training history
    history_path = checkpoint_dir / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    writer.close()
    
    return history


def main():
    """Main training function"""
    print("="*60)
    print("PHASE 3: SIMAM ENHANCEMENT TRAINING")
    print("="*60)
    
    # Set seed
    set_seed(42)
    
    # Device
    device = config.DEVICE
    print(f"\nDevice: {device}")
    
    # Check for Phase 2 checkpoint
    phase2_ckpt = config.PHASE2_CHECKPOINT_DIR / "best_model.pt"
    
    if not phase2_ckpt.exists():
        print(f"\n⚠️  ERROR: Phase 2 checkpoint not found at {phase2_ckpt}")
        print("Please run Phase 2 training first:")
        print("  python train_phase2_sc.py")
        return
    
    # Load datasets
    print("\nLoading datasets...")
    train_csv = config.DATA_DIR / "train_features.csv"
    valid_csv = config.DATA_DIR / "valid_features.csv"
    
    train_dataset = SpeakerDataset(train_csv)
    val_dataset = SpeakerDataset(valid_csv)
    
    print(f"  Train: {len(train_dataset)} utterances")
    print(f"  Valid: {len(val_dataset)} utterances")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.SIMAM_BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn_pad
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.SIMAM_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn_pad
    )
    
    # Create Phase 3 model
    print("\nCreating Phase 3 model (ECAPA-TDNN-SC-SimAM)...")
    model = ECAPA_TDNN_SC_SimAM(
        input_size=config.N_MELS,
        channels=config.CHANNELS,
        attention_channels=config.ATTENTION_CHANNELS,
        se_channels=config.SE_CHANNELS,
        sc_reduction=config.SC_REDUCTION,
        lin_neurons=config.EMBEDDING_DIM,
        simam_eps=config.SIMAM_EPS
    )
    
    # Load Phase 2 checkpoint
    load_phase2_checkpoint(model, phase2_ckpt)
    
    model = model.to(device)
    
    # Loss function (load from Phase 2)
    num_speakers = train_dataset.n_classes
    loss_fn = AAMSoftmaxLoss(
        n_classes=num_speakers,
        embedding_dim=config.EMBEDDING_DIM,
        margin=config.MARGIN,
        scale=config.SCALE
    ).to(device)
    
    # Load Phase 2 loss function weights
    phase2_checkpoint = torch.load(phase2_ckpt, map_location=device)
    loss_fn.load_state_dict(phase2_checkpoint['loss_fn_state_dict'])
    print(f"✓ Loaded Phase 2 loss function (num_speakers: {num_speakers})")
    
    # Optimizer (only trainable parameters)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.SIMAM_LR,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=2
    )
    
    # Train Phase 3
    history = train_phase3(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=config.SIMAM_EPOCHS,
        checkpoint_dir=config.PHASE3_CHECKPOINT_DIR,
        log_dir=config.PHASE3_LOGS_DIR,
        patience=config.SIMAM_PATIENCE
    )
    
    print("\n" + "="*60)
    print("PHASE 3 TRAINING COMPLETE!")
    print("="*60)
    print(f"\nCheckpoint saved to: {config.PHASE3_CHECKPOINT_DIR / 'best_model.pt'}")
    print(f"Logs saved to: {config.PHASE3_LOGS_DIR}")
    print("\nNext step: Run Phase 3 evaluation")
    print("  python evaluate_phase3_simam.py")


if __name__ == "__main__":
    main()
