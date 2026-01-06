"""
Phase 2 Training Script: Self-Calibration (SC) Enhanced ECAPA-TDNN

Loads Phase 1 checkpoint and replaces Res2Net blocks with SC blocks.
Two-stage fine-tuning:
- Stage A: SC Warm-up (freeze all except SC parameters)  
- Stage B: Full Fine-tuning (unfreeze everything)

Phase 2 Objectives:
- Improve channel-wise feature calibration
- Enhance speaker discriminability
- Achieve lower EER than Phase 1 baseline
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json

from models import ECAPA_TDNN_SC, AAMSoftmaxLoss
from data import SpeakerDataset
from utils import compute_eer, compute_min_dcf
import config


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


def load_phase1_checkpoint(model_sc, loss_fn, phase1_ckpt_path, device):
    """
    Load Phase 1 checkpoint into SC-enhanced model
    
    Args:
        model_sc: ECAPA_TDNN_SC instance
        loss_fn: AAMSoftmaxLoss instance
        phase1_ckpt_path: Path to Phase 1 best_model.pt
        device: Device to load to
        
    Returns:
        model_sc, loss_fn with loaded weights
    """
    print(f"\nLoading Phase 1 checkpoint from {phase1_ckpt_path}...")
    
    if not phase1_ckpt_path.exists():
        raise FileNotFoundError(
            f"Phase 1 checkpoint not found at {phase1_ckpt_path}\n"
            "Please ensure Phase 1 training is complete."
        )
    
    checkpoint = torch.load(phase1_ckpt_path, map_location=device)
    
    # Load model weights (strict=False for new SC parameters)
    missing_keys, unexpected_keys = model_sc.load_state_dict(
        checkpoint['model_state_dict'], 
        strict=False
    )
    
    # Load loss function weights (should match exactly)
    loss_fn.load_state_dict(checkpoint['loss_fn_state_dict'])
    
    print(f"✓ Loaded Phase 1 checkpoint")
    print(f"  Phase 1 Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  Phase 1 Val Loss: {checkpoint.get('val_loss', 'unknown'):.4f}")
    print(f"  Missing keys: {len(missing_keys)} (new SC parameters)")
    print(f"  Unexpected keys: {len(unexpected_keys)}")
    
    if missing_keys:
        print(f"  → SC parameters will be randomly initialized")
    
    return model_sc, loss_fn


def freeze_non_sc_parameters(model):
    """
    Freeze all parameters except SC blocks for warmup stage
    
    Args:
        model: ECAPA_TDNN_SC model
    """
    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze SC parameters
    for name, module in model.named_modules():
        if 'scres2net' in name or 'sc' in name:
            for param in module.parameters():
                param.requires_grad = True
    
    # Count trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    print(f"SC Warmup: {trainable:,} / {total:,} parameters trainable ({100*trainable/total:.1f}%)")


def train_epoch(model, loss_fn, dataloader, optimizer, device, epoch, log_interval=10):
    """Train for one epoch"""
    model.train()
    
    total_loss = 0
    correct = 0
    total = 0
    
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
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(loss_fn.parameters()),
            config.GRADIENT_CLIP
        )
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        
        # Compute logits for accuracy
        with torch.no_grad():
            embeddings_norm = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            weight_norm = torch.nn.functional.normalize(loss_fn.weight, p=2, dim=1)
            logits = torch.nn.functional.linear(embeddings_norm, weight_norm) * loss_fn.scale
            pred = logits.argmax(dim=1)
            correct += pred.eq(labels).sum().item()
            total += labels.size(0)
        
        # Update progress bar
        if (batch_idx + 1) % log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            acc = 100. * correct / total
            pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{acc:.2f}%'})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def validate(model, loss_fn, dataloader, device):
    """Validate model"""
    model.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for fbanks, labels, lengths in tqdm(dataloader, desc="Validating"):
            fbanks = fbanks.to(device)
            labels = labels.to(device)
            
            embeddings = model(fbanks, lengths)
            loss = loss_fn(embeddings, labels)
            
            # Compute accuracy
            embeddings_norm = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            weight_norm = torch.nn.functional.normalize(loss_fn.weight, p=2, dim=1)
            logits = torch.nn.functional.linear(embeddings_norm, weight_norm) * loss_fn.scale
            
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += pred.eq(labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def stage_a_sc_warmup(model, loss_fn, train_loader, valid_loader, device, writer):
    """
    Stage A: SC Warmup
    - Freeze all parameters except SC blocks
    - Train for 3-5 epochs
    - Higher learning rate
    """
    print("\n" + "="*60)
    print("STAGE A: SC WARMUP (Frozen backbone, SC trainable)")
    print("="*60)
    
    # Freeze non-SC parameters
    freeze_non_sc_parameters(model)
    
    # Optimizer for SC parameters only (+ loss function)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad] + list(loss_fn.parameters()),
        lr=config.SC_WARMUP_LR,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    best_val_loss = float('inf')
    
    for epoch in range(1, config.SC_WARMUP_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.SC_WARMUP_EPOCHS}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, loss_fn, train_loader, optimizer, device, epoch, config.LOG_INTERVAL
        )
        
        # Validate
        val_loss, val_acc = validate(model, loss_fn, valid_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # TensorBoard logging
        writer.add_scalar('Loss/train_sc_warmup', train_loss, epoch)
        writer.add_scalar('Loss/val_sc_warmup', val_loss, epoch)
        writer.add_scalar('Accuracy/train_sc_warmup', train_acc, epoch)
        writer.add_scalar('Accuracy/val_sc_warmup', val_acc, epoch)
        writer.add_scalar('LR/sc_warmup', optimizer.param_groups[0]['lr'], epoch)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }
            
            save_path = config.PHASE2_CHECKPOINT_DIR / "sc_warmup_best.pt"
            torch.save(checkpoint, save_path)
            print(f"✓ Saved best SC warmup model (val_loss: {val_loss:.4f})")
    
    print(f"\n✓ Stage A completed. Best val loss: {best_val_loss:.4f}")
    
    # Load best warmup model
    print("\nLoading best SC warmup model for Stage B...")
    checkpoint = torch.load(config.PHASE2_CHECKPOINT_DIR / "sc_warmup_best.pt", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    loss_fn.load_state_dict(checkpoint['loss_fn_state_dict'])
    
    return best_val_loss


def stage_b_full_finetuning(model, loss_fn, train_loader, valid_loader, device, writer):
    """
    Stage B: Full Fine-tuning
    - Unfreeze all parameters
    - Lower learning rate
    - Train until convergence
    """
    print("\n" + "="*60)
    print("STAGE B: FULL FINE-TUNING (All parameters trainable)")
    print("="*60)
    
    # Unfreeze all parameters
    for param in model.parameters():
        param.requires_grad = True
    for param in loss_fn.parameters():
        param.requires_grad = True
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Full fine-tuning: {trainable:,} parameters trainable")
    
    # Optimizer with lower learning rate
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(loss_fn.parameters()),
        lr=config.SC_FULL_LR,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(1, config.SC_FULL_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.SC_FULL_EPOCHS}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, loss_fn, train_loader, optimizer, device, epoch, config.LOG_INTERVAL
        )
        
        # Validate
        val_loss, val_acc = validate(model, loss_fn, valid_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # TensorBoard logging
        writer.add_scalar('Loss/train_full', train_loss, epoch)
        writer.add_scalar('Loss/val_full', val_loss, epoch)
        writer.add_scalar('Accuracy/train_full', train_acc, epoch)
        writer.add_scalar('Accuracy/val_full', val_acc, epoch)
        writer.add_scalar('LR/full', optimizer.param_groups[0]['lr'], epoch)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }
            
            save_path = config.PHASE2_CHECKPOINT_DIR / "best_model.pt"
            torch.save(checkpoint, save_path)
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter} epochs")
            
            if patience_counter >= config.PATIENCE:
                print(f"\nEarly stopping after {epoch} epochs")
                break
    
    print(f"\n✓ Stage B completed. Best val loss: {best_val_loss:.4f}")
    
    return best_val_loss


def main():
    # Set seed
    set_seed(config.SEED)
    
    print("Configuration loaded. Using device:", config.DEVICE)
    print("\n" + "="*60)
    print("PHASE 2: SC-ENHANCED ECAPA-TDNN FINE-TUNING")
    print("="*60)
    
    # Check for feature CSVs
    train_csv = config.DATA_DIR / "train_features.csv"
    valid_csv = config.DATA_DIR / "valid_features.csv"
    
    if not train_csv.exists() or not valid_csv.exists():
        print(f"\n⚠️  ERROR: Feature CSVs not found!")
        print(f"Expected locations:")
        print(f"  Train: {train_csv}")
        print(f"  Valid: {valid_csv}")
        print(f"\nTrain CSV exists: {train_csv.exists()}")
        print(f"Valid CSV exists: {valid_csv.exists()}")
        print(f"\nconfig.BASE_DIR: {config.BASE_DIR}")
        print(f"config.DATA_DIR: {config.DATA_DIR}")
        print(f"\nIf using Colab, ensure config_colab.py was copied to config.py:")
        print(f"  !cp config_colab.py config.py")
        return
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = SpeakerDataset(train_csv, augment=True)
    valid_dataset = SpeakerDataset(valid_csv, augment=False)
    
    print(f"Dataset loaded: {len(train_dataset)} utterances, {train_dataset.n_classes} speakers")
    print(f"Dataset loaded: {len(valid_dataset)} utterances, {valid_dataset.n_classes} speakers")
    print(f"Number of training speakers: {train_dataset.n_classes}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.SC_WARMUP_BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.SC_WARMUP_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    # Initialize SC-enhanced model
    print("\nInitializing SC-enhanced ECAPA-TDNN model...")
    model = ECAPA_TDNN_SC(
        input_size=config.N_MELS,
        lin_neurons=config.EMBEDDING_DIM,
        channels=config.CHANNELS,
        attention_channels=config.ATTENTION_CHANNELS,
        se_channels=config.SE_CHANNELS,
        sc_reduction=config.SC_REDUCTION
    ).to(config.DEVICE)
    
    # Initialize loss
    print("\nInitializing AAM-Softmax loss...")
    loss_fn = AAMSoftmaxLoss(
        embedding_dim=config.EMBEDDING_DIM,
        n_classes=train_dataset.n_classes,
        margin=config.MARGIN,
        scale=config.SCALE
    ).to(config.DEVICE)
    
    # Load Phase 1 checkpoint (from phase1_results directory)
    phase1_ckpt = config.BASE_DIR / "phase1_results" / "checkpoints" / "best_model.pt"
    model, loss_fn = load_phase1_checkpoint(model, loss_fn, phase1_ckpt, config.DEVICE)
    
    # Setup TensorBoard
    writer = SummaryWriter(config.PHASE2_LOGS_DIR)
    
    # Stage A: SC Warmup
    best_warmup_loss = stage_a_sc_warmup(model, loss_fn, train_loader, valid_loader, config.DEVICE, writer)
    
    # Stage B: Full Fine-tuning
    # Create new dataloaders with full batch size
    train_loader_full = DataLoader(
        train_dataset,
        batch_size=config.SC_FULL_BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    valid_loader_full = DataLoader(
        valid_dataset,
        batch_size=config.SC_FULL_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    best_full_loss = stage_b_full_finetuning(model, loss_fn, train_loader_full, valid_loader_full, config.DEVICE, writer)
    
    writer.close()
    
    print("\n" + "="*60)
    print("PHASE 2 TRAINING COMPLETE!")
    print("="*60)
    print(f"\nBest model saved to: {config.PHASE2_CHECKPOINT_DIR / 'best_model.pt'}")
    print(f"TensorBoard logs: {config.PHASE2_LOGS_DIR}")
    print("\nNext step: Run evaluation")
    print("  python evaluate_phase2_sc.py")


if __name__ == "__main__":
    main()
