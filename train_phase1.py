"""
Phase 1 Training Script: Two-Stage Fine-Tuning of Pretrained ECAPA-TDNN

Stage A (Warmup): Train only AAM-Softmax classifier with frozen backbone
Stage B (Full Adaptation): Fine-tune entire model end-to-end
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json

from models import ECAPA_TDNN, AAMSoftmaxLoss
from data import SpeakerDataset, collate_fn_pad
from utils import compute_eer, compute_min_dcf
import config


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_pretrained_model(model, pretrained_path, strict=False):
    """
    Load pretrained ECAPA-TDNN weights
    
    Args:
        model: ECAPA-TDNN model instance
        pretrained_path: Path to pretrained checkpoint
        strict: Whether to enforce strict loading
    """
    if not pretrained_path.exists():
        print(f"⚠️  Pretrained model not found at {pretrained_path}")
        print("⚠️  Starting with random initialization")
        print("⚠️  To use pretrained weights, download from SpeechBrain and place at:")
        print(f"    {pretrained_path}")
        return model
    
    try:
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        # Load weights
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
        
        if not strict:
            print(f"✓ Loaded pretrained weights from {pretrained_path}")
            if missing_keys:
                print(f"  Missing keys: {len(missing_keys)} (expected for new heads)")
            if unexpected_keys:
                print(f"  Unexpected keys: {len(unexpected_keys)} (ignored)")
        else:
            print(f"✓ Loaded pretrained weights (strict mode)")
        
    except Exception as e:
        print(f"⚠️  Error loading pretrained weights: {e}")
        print("⚠️  Starting with random initialization")
    
    return model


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
        
        # Compute accuracy
        with torch.no_grad():
            predictions, _ = loss_fn.predict(embeddings)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
        
        # Update progress bar
        if (batch_idx + 1) % log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            accuracy = 100.0 * correct / total
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{accuracy:.2f}%'
            })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


@torch.no_grad()
def validate(model, loss_fn, dataloader, device):
    """Validate the model"""
    model.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    for fbanks, labels, lengths in tqdm(dataloader, desc="Validating"):
        fbanks = fbanks.to(device)
        labels = labels.to(device)
        
        # Forward pass
        embeddings = model(fbanks, lengths)
        loss = loss_fn(embeddings, labels)
        
        total_loss += loss.item()
        
        # Compute accuracy
        predictions, _ = loss_fn.predict(embeddings)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def stage_a_warmup(model, loss_fn, train_loader, valid_loader, device, writer):
    """
    Stage A: Warmup training with frozen backbone
    Only train the AAM-Softmax classifier
    """
    print("\n" + "="*60)
    print("STAGE A: WARMUP (Frozen Backbone)")
    print("="*60)
    
    # Freeze ECAPA backbone
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze AAM-Softmax
    for param in loss_fn.parameters():
        param.requires_grad = True
    
    # Optimizer (only AAM-Softmax parameters)
    optimizer = torch.optim.Adam(
        loss_fn.parameters(),
        lr=config.WARMUP_LR,
        weight_decay=config.WEIGHT_DECAY
    )
    
    best_val_loss = float('inf')
    
    for epoch in range(1, config.WARMUP_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.WARMUP_EPOCHS}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, loss_fn, train_loader, optimizer, device, epoch, config.LOG_INTERVAL
        )
        
        # Validate
        val_loss, val_acc = validate(model, loss_fn, valid_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # TensorBoard logging
        writer.add_scalar('Warmup/Train_Loss', train_loss, epoch)
        writer.add_scalar('Warmup/Train_Acc', train_acc, epoch)
        writer.add_scalar('Warmup/Val_Loss', val_loss, epoch)
        writer.add_scalar('Warmup/Val_Acc', val_acc, epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }
            torch.save(checkpoint, config.CHECKPOINT_DIR / "warmup_best.pt")
            print(f"✓ Saved best warmup model (val_loss: {val_loss:.4f})")
    
    # Save final warmup model
    checkpoint = {
        'epoch': config.WARMUP_EPOCHS,
        'model_state_dict': model.state_dict(),
        'loss_fn_state_dict': loss_fn.state_dict(),
        'val_loss': val_loss,
        'val_acc': val_acc
    }
    torch.save(checkpoint, config.CHECKPOINT_DIR / "warmup_last.pt")
    
    print(f"\n✓ Stage A completed. Best val loss: {best_val_loss:.4f}")
    
    return best_val_loss


def stage_b_full_adaptation(model, loss_fn, train_loader, valid_loader, device, writer):
    """
    Stage B: Full adaptation with unfrozen backbone
    Fine-tune the entire model end-to-end
    """
    print("\n" + "="*60)
    print("STAGE B: FULL ADAPTATION (Unfrozen Backbone)")
    print("="*60)
    
    # Unfreeze entire model
    for param in model.parameters():
        param.requires_grad = True
    
    for param in loss_fn.parameters():
        param.requires_grad = True
    
    # Optimizer (all parameters)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(loss_fn.parameters()),
        lr=config.FULL_LR,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(1, config.FULL_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.FULL_EPOCHS}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, loss_fn, train_loader, optimizer, device, epoch, config.LOG_INTERVAL
        )
        
        # Validate
        val_loss, val_acc = validate(model, loss_fn, valid_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # TensorBoard logging
        writer.add_scalar('Full/Train_Loss', train_loss, epoch)
        writer.add_scalar('Full/Train_Acc', train_acc, epoch)
        writer.add_scalar('Full/Val_Loss', val_loss, epoch)
        writer.add_scalar('Full/Val_Acc', val_acc, epoch)
        writer.add_scalar('Full/LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save checkpoint
        if epoch % config.SAVE_INTERVAL == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }
            torch.save(checkpoint, config.CHECKPOINT_DIR / f"full_epoch_{epoch}.pt")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }
            torch.save(checkpoint, config.CHECKPOINT_DIR / "best_model.pt")
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"Patience: {patience_counter}/{config.PATIENCE}")
        
        # Early stopping
        if patience_counter >= config.PATIENCE:
            print(f"\n⚠️  Early stopping triggered after {epoch} epochs")
            break
    
    print(f"\n✓ Stage B completed. Best val loss: {best_val_loss:.4f}")
    
    return best_val_loss


def main():
    """Main training function"""
    print("="*60)
    print("PHASE 1: PRETRAINED ECAPA-TDNN FINE-TUNING")
    print("="*60)
    
    # Set seed
    set_seed(config.SEED)
    
    # Check for feature CSVs
    train_csv = config.DATA_DIR / "train_features.csv"
    valid_csv = config.DATA_DIR / "valid_features.csv"
    
    if not train_csv.exists():
        print(f"\n⚠️  ERROR: {train_csv} not found!")
        print("Please run the following commands first:")
        print("  1. python data/prepare_csv.py")
        print("  2. python data/prepare_features.py")
        return
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = SpeakerDataset(train_csv, augment=True)
    valid_dataset = SpeakerDataset(valid_csv, augment=False)
    
    n_classes = train_dataset.n_classes
    print(f"Number of training speakers: {n_classes}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.WARMUP_BATCH_SIZE,
        shuffle=True,
        num_workers=config.WARMUP_NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.WARMUP_BATCH_SIZE,
        shuffle=False,
        num_workers=config.WARMUP_NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    # Initialize model
    print("\nInitializing ECAPA-TDNN model...")
    model = ECAPA_TDNN(
        input_size=config.INPUT_SIZE,
        channels=config.CHANNELS,
        kernel_sizes=config.KERNEL_SIZES,
        dilations=config.DILATIONS,
        attention_channels=config.ATTENTION_CHANNELS,
        se_channels=config.SE_CHANNELS,
        lin_neurons=config.EMBEDDING_DIM
    )
    
    # Load pretrained weights
    print("\nLoading pretrained weights...")
    model = load_pretrained_model(model, config.PRETRAINED_ECAPA_PATH, strict=False)
    
    model = model.to(config.DEVICE)
    
    # Initialize AAM-Softmax loss
    print("\nInitializing AAM-Softmax loss...")
    loss_fn = AAMSoftmaxLoss(
        n_classes=n_classes,
        embedding_dim=config.EMBEDDING_DIM,
        margin=config.MARGIN,
        scale=config.SCALE
    ).to(config.DEVICE)
    
    # TensorBoard writer
    writer = SummaryWriter(config.LOGS_DIR)
    
    # Stage A: Warmup
    best_warmup_loss = stage_a_warmup(model, loss_fn, train_loader, valid_loader, config.DEVICE, writer)
    
    # Load best warmup model for Stage B
    print("\nLoading best warmup model for Stage B...")
    checkpoint = torch.load(config.CHECKPOINT_DIR / "warmup_best.pt")
    model.load_state_dict(checkpoint['model_state_dict'])
    loss_fn.load_state_dict(checkpoint['loss_fn_state_dict'])
    
    # Update batch size for Stage B
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.FULL_BATCH_SIZE,
        shuffle=True,
        num_workers=config.FULL_NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.FULL_BATCH_SIZE,
        shuffle=False,
        num_workers=config.FULL_NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=True
    )
    
    # Stage B: Full adaptation
    best_full_loss = stage_b_full_adaptation(model, loss_fn, train_loader, valid_loader, config.DEVICE, writer)
    
    # Save training summary
    summary = {
        'n_classes': n_classes,
        'n_train_samples': len(train_dataset),
        'n_valid_samples': len(valid_dataset),
        'warmup_epochs': config.WARMUP_EPOCHS,
        'warmup_lr': config.WARMUP_LR,
        'best_warmup_loss': best_warmup_loss,
        'full_epochs': config.FULL_EPOCHS,
        'full_lr': config.FULL_LR,
        'best_full_loss': best_full_loss,
        'embedding_dim': config.EMBEDDING_DIM,
        'margin': config.MARGIN,
        'scale': config.SCALE
    }
    
    with open(config.OUTPUT_DIR / "training_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    writer.close()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"Best model saved at: {config.CHECKPOINT_DIR / 'best_model.pt'}")
    print("\nNext step: Run evaluation")
    print("  python evaluate.py")


if __name__ == "__main__":
    main()
