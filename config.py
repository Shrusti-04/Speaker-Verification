"""
Configuration for Phase 1: Pretrained ECAPA-TDNN Fine-tuning
"""

import torch
from pathlib import Path

# ============================================================
# PATHS
# ============================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data_speaker_split"
PRETRAINED_DIR = BASE_DIR / "pretrained"
OUTPUT_DIR = BASE_DIR / "phase1_pretrained_baseline"

# Phase 1 output structure
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
EMBEDDING_DIR = OUTPUT_DIR / "embeddings"
SCORES_DIR = OUTPUT_DIR / "scores"
PLOTS_DIR = OUTPUT_DIR / "plots"
LOGS_DIR = OUTPUT_DIR / "logs"

# Phase 2 output structure (Self-Calibration)
PHASE2_OUTPUT_DIR = BASE_DIR / "phase2_sc_results"
PHASE2_CHECKPOINT_DIR = PHASE2_OUTPUT_DIR / "checkpoints"
PHASE2_EMBEDDING_DIR = PHASE2_OUTPUT_DIR / "embeddings"
PHASE2_SCORES_DIR = PHASE2_OUTPUT_DIR / "scores"
PHASE2_PLOTS_DIR = PHASE2_OUTPUT_DIR / "plots"
PHASE2_LOGS_DIR = PHASE2_OUTPUT_DIR / "logs"

# Phase 3 output structure (SC + SimAM)
PHASE3_OUTPUT_DIR = BASE_DIR / "phase3_simam_results"
PHASE3_CHECKPOINT_DIR = PHASE3_OUTPUT_DIR / "checkpoints"
PHASE3_EMBEDDING_DIR = PHASE3_OUTPUT_DIR / "embeddings"
PHASE3_SCORES_DIR = PHASE3_OUTPUT_DIR / "scores"
PHASE3_PLOTS_DIR = PHASE3_OUTPUT_DIR / "plots"
PHASE3_LOGS_DIR = PHASE3_OUTPUT_DIR / "logs"

# Create directories
for dir_path in [CHECKPOINT_DIR, EMBEDDING_DIR, SCORES_DIR, PLOTS_DIR, LOGS_DIR, PRETRAINED_DIR,
                 PHASE2_CHECKPOINT_DIR, PHASE2_EMBEDDING_DIR, PHASE2_SCORES_DIR, PHASE2_PLOTS_DIR, PHASE2_LOGS_DIR,
                 PHASE3_CHECKPOINT_DIR, PHASE3_EMBEDDING_DIR, PHASE3_SCORES_DIR, PHASE3_PLOTS_DIR, PHASE3_LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# CSV files (to be generated)
TRAIN_CSV = BASE_DIR / "train.csv"
VALID_CSV = BASE_DIR / "valid.csv"
TEST_CSV = BASE_DIR / "test.csv"

# Pretrained model path
PRETRAINED_ECAPA_PATH = PRETRAINED_DIR / "pretrained_ecapa.ckpt"

# ============================================================
# AUDIO & FEATURE EXTRACTION
# ============================================================
SAMPLE_RATE = 8000  # 8 kHz (narrowband)
N_MELS = 80
WINDOW_SIZE = 25  # ms
HOP_SIZE = 10  # ms
WIN_LENGTH = int(SAMPLE_RATE * WINDOW_SIZE / 1000)  # 200 samples
HOP_LENGTH = int(SAMPLE_RATE * HOP_SIZE / 1000)  # 80 samples
N_FFT = 512

# ============================================================
# MODEL ARCHITECTURE
# ============================================================
# ECAPA-TDNN configuration (matching SpeechBrain pretrained)
INPUT_SIZE = 80  # FBANK features
CHANNELS = [1024, 1024, 1024, 1024, 3072]
KERNEL_SIZES = [5, 3, 3, 3, 1]
DILATIONS = [1, 2, 3, 4, 1]
ATTENTION_CHANNELS = 128
SE_CHANNELS = 128
EMBEDDING_DIM = 192  # Final speaker embedding dimension

# Phase 2: Self-Calibration parameters
SC_REDUCTION = 4  # Channel reduction factor for SC blocks

# Phase 3: SimAM parameters
SIMAM_EPS = 1e-4  # Epsilon for numerical stability (parameter-free)

# ============================================================
# AAM-SOFTMAX LOSS
# ============================================================
MARGIN = 0.2  # Angular margin
SCALE = 30  # Scaling factor

# ============================================================
# TRAINING - STAGE A (WARMUP)
# ============================================================
WARMUP_EPOCHS = 10
WARMUP_LR = 1e-3
WARMUP_BATCH_SIZE = 64
WARMUP_NUM_WORKERS = 4

# ============================================================
# TRAINING - STAGE B (FULL ADAPTATION)
# ============================================================
FULL_EPOCHS = 50
FULL_LR = 1e-4
FULL_BATCH_SIZE = 32
FULL_NUM_WORKERS = 4
PATIENCE = 10  # Early stopping patience

# ============================================================
# PHASE 2 TRAINING - SC ENHANCEMENT
# ============================================================
# Stage A: SC Warmup (freeze backbone, train SC only)
SC_WARMUP_EPOCHS = 5
SC_WARMUP_LR = 1e-3
SC_WARMUP_BATCH_SIZE = 64

# Stage B: Full Fine-tuning (unfreeze all)
SC_FULL_EPOCHS = 40
SC_FULL_LR = 1e-4
SC_FULL_BATCH_SIZE = 32
NUM_WORKERS = 4

# ============================================================
# PHASE 3 TRAINING - SIMAM FINE-TUNING (Lightweight)
# ============================================================
SIMAM_EPOCHS = 8  # Short fine-tuning: 5-8 epochs
SIMAM_LR = 1e-4  # Low learning rate
SIMAM_BATCH_SIZE = 32  # Standard batch size
SIMAM_PATIENCE = 5  # Early stopping patience

# ============================================================
# OPTIMIZATION
# ============================================================
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 5.0

# ============================================================
# EVALUATION
# ============================================================
# minDCF parameters
PTARGET = 0.01
CFA = 1.0
CMISS = 1.0

# ============================================================
# DEVICE
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# ============================================================
# LOGGING
# ============================================================
LOG_INTERVAL = 10  # Log every N batches
SAVE_INTERVAL = 5  # Save checkpoint every N epochs

print(f"Configuration loaded. Using device: {DEVICE}")
