# Phase 1: Pretrained ECAPA-TDNN Fine-Tuning for Speaker Verification

## 📋 Project Structure

```
.
├── config.py                    # Configuration and hyperparameters
├── requirements.txt             # Python dependencies
├── download_pretrained.py       # Helper to download pretrained weights
├── models/
│   ├── ecapa_tdnn.py           # ECAPA-TDNN architecture
│   └── aam_softmax.py          # AAM-Softmax loss
├── data/
│   ├── dataset.py              # Dataset classes
│   ├── prepare_csv.py          # Generate CSV manifests
│   └── prepare_features.py     # Extract FBANK features
├── utils/
│   ├── metrics.py              # EER and minDCF computation
│   └── plotting.py             # EER and DET curve plotting
├── train_phase1.py             # Two-stage training script
├── evaluate.py                 # Evaluation pipeline
├── data_speaker_split/         # Audio data directory
│   ├── split_info.json
│   ├── train/
│   ├── val/
│   └── test/
└── phase1_pretrained_baseline/ # Output directory (created during training)
    ├── checkpoints/
    ├── embeddings/
    ├── scores/
    ├── plots/
    └── logs/
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

**Step 2.1: Generate CSV files**

```bash
python data/prepare_csv.py
```

This creates:

- `train.csv` (250 speakers, ~12K files)
- `valid.csv` (50 speakers, ~2.5K files)
- `test.csv` (51 speakers, ~2.6K files)

**Step 2.2: Extract FBANK features**

```bash
python data/prepare_features.py
```

This extracts 80-dimensional log Mel-Filterbank features and saves them as `.pt` tensors.

Configuration:

- Sampling rate: 8 kHz
- Window: 25 ms (200 samples)
- Hop: 10 ms (80 samples)
- Mel bands: 80

### 3. Download Pretrained Weights (Optional but Recommended)

```bash
python download_pretrained.py
```

Follow the instructions to download SpeechBrain's VoxCeleb-pretrained ECAPA-TDNN weights.

**Alternative:** Train without pretrained weights (random initialization)

### 4. Train Phase 1 Model

```bash
python train_phase1.py
```

**Two-Stage Training:**

**Stage A: Warmup (5-10 epochs)**

- Frozen ECAPA backbone
- Train only AAM-Softmax classifier
- Learning rate: 1e-3
- Batch size: 64

**Stage B: Full Adaptation (up to 50 epochs)**

- Unfreeze entire model
- Fine-tune end-to-end
- Learning rate: 1e-4
- Batch size: 32
- Early stopping with patience=10

**Outputs:**

- `phase1_pretrained_baseline/checkpoints/warmup_best.pt`
- `phase1_pretrained_baseline/checkpoints/best_model.pt`
- TensorBoard logs in `phase1_pretrained_baseline/logs/`

**Monitor training:**

```bash
tensorboard --logdir phase1_pretrained_baseline/logs
```

### 5. Evaluate on Test Set

```bash
python evaluate.py
```

**Evaluation Pipeline:**

1. Extract embeddings for all test utterances
2. Generate verification trials (same/different speaker pairs)
3. Compute cosine similarity scores
4. Calculate metrics: EER, minDCF
5. Generate plots: EER curve, DET curve

**Outputs:**

- `phase1_pretrained_baseline/embeddings/test_embeddings.npz`
- `phase1_pretrained_baseline/scores/scores.txt`
- `phase1_pretrained_baseline/scores/labels.txt`
- `phase1_pretrained_baseline/plots/eer_curve.png`
- `phase1_pretrained_baseline/plots/det_curve.png`
- `phase1_pretrained_baseline/metrics.txt`
- `phase1_pretrained_baseline/metrics.json`

## 📊 Evaluation Metrics

### Equal Error Rate (EER)

- Point where False Acceptance Rate = False Rejection Rate
- Lower is better
- Reported as percentage

### Minimum Detection Cost Function (minDCF)

- Cost-weighted error metric
- Parameters:
  - Ptarget = 0.01 (prior probability)
  - Cfa = 1.0 (false acceptance cost)
  - Cmiss = 1.0 (false rejection cost)
- Lower is better

### Plots

- **EER Curve**: FAR vs FRR across thresholds
- **DET Curve**: Detection Error Tradeoff in normal deviate scale

## 🔧 Configuration

Key hyperparameters in `config.py`:

```python
# Model
EMBEDDING_DIM = 192
CHANNELS = [1024, 1024, 1024, 1024, 3072]
ATTENTION_CHANNELS = 128
SE_CHANNELS = 128

# Loss
MARGIN = 0.2  # Angular margin
SCALE = 30    # Scaling factor

# Training - Stage A
WARMUP_EPOCHS = 10
WARMUP_LR = 1e-3
WARMUP_BATCH_SIZE = 64

# Training - Stage B
FULL_EPOCHS = 50
FULL_LR = 1e-4
FULL_BATCH_SIZE = 32
PATIENCE = 10
```

## 📈 Expected Results

After Phase 1 training, you should see:

- ✅ Converged training and validation loss
- ✅ EER curve with clear EER point
- ✅ DET curve showing error tradeoff
- ✅ Baseline metrics for comparison with future phases

## 🔒 Phase 1 Lock

Once training and evaluation are complete:

- ❌ Do NOT retrain
- ❌ Do NOT modify architecture
- ❌ Do NOT change loss function

The Phase 1 model becomes the **REFERENCE SYSTEM** for all future phases.

## 🐛 Troubleshooting

**Issue: CUDA out of memory**

- Reduce batch size in `config.py`
- Try: `WARMUP_BATCH_SIZE = 32`, `FULL_BATCH_SIZE = 16`

**Issue: Pretrained weights not found**

- Run `python download_pretrained.py` for instructions
- Or continue with random initialization (acceptable but slower)

**Issue: CSV files not found**

- Run `python data/prepare_csv.py` first

**Issue: Feature files not found**

- Run `python data/prepare_features.py` after generating CSVs

## 📚 References

- ECAPA-TDNN: [Desplanques et al., 2020](https://arxiv.org/abs/2005.07143)
- AAM-Softmax: [Deng et al., 2019](https://arxiv.org/abs/1801.07698)
- SpeechBrain: [Ravanelli et al., 2021](https://github.com/speechbrain/speechbrain)

## 🎯 Next Steps

After completing Phase 1:

1. Document baseline performance
2. Proceed to Phase 2: Enhancement phases (SC, SimAM, MTDY)
3. Compare all phases against Phase 1 baseline
