# Phase 1 Quick Reference Guide

## 🚀 One-Command Execution

```bash
python run_phase1.py
```

## 📋 Step-by-Step Execution

### 1. Test Components (Optional but Recommended)

```bash
python test_components.py
```

**Purpose**: Verify all modules work correctly  
**Time**: ~10 seconds  
**Output**: Test results for all components

### 2. Generate CSV Manifests

```bash
python data/prepare_csv.py
```

**Purpose**: Create train/valid/test CSV files from audio directories  
**Time**: ~30 seconds  
**Output**: `train.csv`, `valid.csv`, `test.csv`

### 3. Extract FBANK Features

```bash
python data/prepare_features.py
```

**Purpose**: Extract 80-dim log Mel-Filterbank features from WAV files  
**Time**: ~30-60 minutes (17K files)  
**Output**: `.pt` feature files + feature CSVs

### 4. Download Pretrained Weights (Optional)

```bash
python download_pretrained.py
```

**Purpose**: Instructions to get VoxCeleb-pretrained ECAPA-TDNN  
**Time**: Manual step  
**Output**: `pretrained/pretrained_ecapa.ckpt` (if downloaded)

### 5. Train Phase 1 Model

```bash
python train_phase1.py
```

**Purpose**: Two-stage fine-tuning (warmup + full adaptation)  
**Time**: 2-4 hours (depends on GPU)  
**Output**: `phase1_pretrained_baseline/checkpoints/best_model.pt`

**Monitor training:**

```bash
tensorboard --logdir phase1_pretrained_baseline/logs
```

### 6. Evaluate on Test Set

```bash
python evaluate.py
```

**Purpose**: Extract embeddings, compute metrics, generate plots  
**Time**: ~5-10 minutes  
**Output**: EER, minDCF, plots in `phase1_pretrained_baseline/`

## 📊 Expected Results Structure

```
phase1_pretrained_baseline/
├── checkpoints/
│   ├── warmup_best.pt          # Best warmup checkpoint
│   ├── warmup_last.pt          # Last warmup epoch
│   ├── best_model.pt           # ⭐ REFERENCE MODEL
│   └── full_epoch_*.pt         # Periodic checkpoints
├── embeddings/
│   ├── test_embeddings.npz     # All test embeddings
│   └── test_metadata.csv       # Utterance metadata
├── scores/
│   ├── scores.txt              # Cosine similarities
│   └── labels.txt              # Ground truth labels
├── plots/
│   ├── eer_curve.png           # EER curve
│   └── det_curve.png           # DET curve
├── logs/                        # TensorBoard logs
├── metrics.txt                  # Human-readable results
├── metrics.json                 # Machine-readable results
└── training_summary.json        # Training statistics
```

## 🎯 Key Metrics to Check

After evaluation, check `phase1_pretrained_baseline/metrics.txt`:

```
EER: X.XX%              ← Lower is better
minDCF: 0.XXXX         ← Lower is better
```

Typical ranges for good performance:

- EER: 1-5% (excellent), 5-10% (good), >10% (needs improvement)
- minDCF: 0.01-0.10 (excellent), 0.10-0.30 (good), >0.30 (needs improvement)

## 🔧 Common Commands

### Check Project Structure

```bash
python show_structure.py
```

### View Configuration

```bash
python -c "import config; print(config.DEVICE)"
```

### Test Single Component

```bash
python models/ecapa_tdnn.py    # Test ECAPA-TDNN
python models/aam_softmax.py   # Test AAM-Softmax
python utils/metrics.py        # Test metrics
python utils/plotting.py       # Test plotting
```

### Resume Training (if interrupted)

Modify `train_phase1.py` to load from checkpoint and continue.

### Re-evaluate with Different Model

```bash
# In evaluate.py, change:
# best_model_path = config.CHECKPOINT_DIR / "warmup_best.pt"
python evaluate.py
```

## 🐛 Troubleshooting

### Issue: CUDA out of memory

**Solution**: Edit `config.py`

```python
WARMUP_BATCH_SIZE = 32  # Reduce from 64
FULL_BATCH_SIZE = 16    # Reduce from 32
```

### Issue: Training too slow

**Solution**:

- Check GPU is being used: `python -c "import torch; print(torch.cuda.is_available())"`
- Reduce `num_workers` in config: `WARMUP_NUM_WORKERS = 0`
- Use smaller dataset for testing

### Issue: CSV files not found

**Solution**: Run preparation steps first

```bash
python data/prepare_csv.py
```

### Issue: Feature files not found

**Solution**: Extract features

```bash
python data/prepare_features.py
```

### Issue: Pretrained weights not found

**Solution**: Either download them OR train without (random init)

## 📈 Monitoring Training

### Via TensorBoard

```bash
tensorboard --logdir phase1_pretrained_baseline/logs
```

Open browser: http://localhost:6006

**Metrics to watch:**

- Train/Val Loss (should decrease)
- Train/Val Accuracy (should increase)
- Learning Rate (should decrease with scheduler)

### Via Console Output

Training prints:

- Epoch number
- Train loss & accuracy
- Validation loss & accuracy
- Best model saves

## 🎓 Understanding Outputs

### Checkpoints

- `warmup_best.pt`: Best Stage A model (frozen backbone)
- `best_model.pt`: Best Stage B model (full fine-tuning) ⭐
- Use `best_model.pt` for all evaluations and future phases

### Embeddings

- 192-dimensional L2-normalized vectors
- One per utterance in test set
- Used for cosine similarity computation

### Scores & Labels

- `scores.txt`: Cosine similarities (one per trial pair)
- `labels.txt`: Ground truth (1=same speaker, 0=different)

### Plots

- **EER Curve**: Shows FAR and FRR across thresholds
  - Intersection point = EER
- **DET Curve**: Normal deviate scale
  - Better visualization of extreme error rates

## 🔒 Phase 1 Completion Checklist

- [ ] All components tested (`test_components.py`)
- [ ] CSV manifests generated
- [ ] FBANK features extracted
- [ ] Model trained successfully
- [ ] Best checkpoint saved
- [ ] Evaluation completed
- [ ] Metrics recorded
- [ ] Plots generated
- [ ] Results documented

Once all checked, Phase 1 is **LOCKED** and becomes the reference baseline.

## 🚦 Next Steps After Phase 1

1. **Document baseline performance**

   - Record EER and minDCF values
   - Save plots for paper/presentation

2. **Backup reference model**

   ```bash
   cp phase1_pretrained_baseline/checkpoints/best_model.pt \
      reference_baseline.pt
   ```

3. **Proceed to Phase 2**
   - Implement enhancements (SC, SimAM, MTDY)
   - Compare against Phase 1 baseline

## 💡 Tips for Best Results

1. **Use pretrained weights** for faster convergence
2. **Monitor validation loss** to avoid overfitting
3. **Check GPU utilization** for efficiency
4. **Save intermediate checkpoints** in case of crashes
5. **Document hyperparameters** for reproducibility

## 📞 Getting Help

If you encounter issues:

1. Check error messages carefully
2. Verify prerequisites (data, packages)
3. Review configuration in `config.py`
4. Check file paths are correct
5. Ensure GPU drivers are up to date (if using CUDA)

---

**Quick Links:**

- Full documentation: [README.md](README.md)
- Implementation details: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md)
- Complete summary: [PHASE1_SUMMARY.md](PHASE1_SUMMARY.md)
