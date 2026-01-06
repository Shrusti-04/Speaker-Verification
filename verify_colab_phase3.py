"""
Phase 3 Colab Setup Verification
Run this in Colab to verify all files are in place before training
"""

from pathlib import Path
import sys

# Add project to path
sys.path.insert(0, '/content/project')

print("="*60)
print("PHASE 3 COLAB SETUP VERIFICATION")
print("="*60)

# Check if config file exists first
config_path = Path('/content/project/config_colab_phase3.py')
if not config_path.exists():
    print("\n❌ CRITICAL: config_colab_phase3.py NOT FOUND!")
    print("\nPlease upload config_colab_phase3.py to /content/project/")
    print("\nSteps:")
    print("  1. Use the file browser on the left")
    print("  2. Navigate to /content/project/")
    print("  3. Upload config_colab_phase3.py")
    print("\nOr use code:")
    print("  from google.colab import files")
    print("  files.upload()  # Then select config_colab_phase3.py")
    sys.exit(1)

# Force reload config to avoid cached version
if 'config_colab_phase3' in sys.modules:
    del sys.modules['config_colab_phase3']

# Import config
try:
    import config_colab_phase3 as config
    print("\n✓ Config imported successfully")
    print(f"  Device: {config.DEVICE}")
    print(f"  Valid CSV path: {config.VALID_CSV}")  # Debug: show what path is loaded
except Exception as e:
    print(f"\n✗ Config import failed: {e}")
    print("\nMake sure config_colab_phase3.py is valid Python code")
    sys.exit(1)

# Track issues
issues = []

# 1. Check Phase 2 checkpoint
print("\n1. Checking Phase 2 checkpoint...")
phase2_ckpt = config.PHASE2_CHECKPOINT_DIR / "best_model.pt"
if phase2_ckpt.exists():
    size_mb = phase2_ckpt.stat().st_size / (1024**2)
    print(f"   ✓ Phase 2 checkpoint found: {phase2_ckpt}")
    print(f"     Size: {size_mb:.1f} MB")
else:
    print(f"   ✗ Phase 2 checkpoint NOT FOUND: {phase2_ckpt}")
    issues.append("Phase 2 checkpoint missing")

# 2. Check data CSVs
print("\n2. Checking data CSVs...")
for csv_name, csv_path in [
    ("Train", config.TRAIN_CSV),
    ("Valid", config.VALID_CSV),
    ("Test", config.TEST_CSV)
]:
    if csv_path.exists():
        with open(csv_path) as f:
            num_lines = sum(1 for _ in f) - 1  # Exclude header
        print(f"   ✓ {csv_name} CSV: {csv_path} ({num_lines} utterances)")
    else:
        print(f"   ✗ {csv_name} CSV NOT FOUND: {csv_path}")
        issues.append(f"{csv_name} CSV missing")

# 3. Check model files
print("\n3. Checking model files...")
model_files = [
    "models/__init__.py",
    "models/simam.py",
    "models/sc_block.py",
    "models/ecapa_tdnn.py",
    "models/ecapa_tdnn_sc.py",
    "models/ecapa_tdnn_sc_simam.py",
    "models/aam_softmax.py"
    # Note: se_res2net.py not needed - Res2Net classes are in ecapa_tdnn.py
]

for model_file in model_files:
    file_path = Path("/content/project") / model_file
    if file_path.exists():
        print(f"   ✓ {model_file}")
    else:
        print(f"   ✗ {model_file} NOT FOUND")
        issues.append(f"{model_file} missing")

# 4. Check training script
print("\n4. Checking training script...")
train_script = Path("/content/project/train_phase3_simam.py")
if train_script.exists():
    print(f"   ✓ train_phase3_simam.py")
else:
    print(f"   ✗ train_phase3_simam.py NOT FOUND")
    issues.append("Training script missing")

# 5. Check data and utils packages
print("\n5. Checking data/utils packages...")
for package in ["data", "utils"]:
    pkg_path = Path("/content/project") / package / "__init__.py"
    if pkg_path.exists():
        print(f"   ✓ {package}/ package")
    else:
        print(f"   ✗ {package}/ package NOT FOUND")
        issues.append(f"{package} package missing")

# 6. Test model import
print("\n6. Testing model imports...")
try:
    from models import ECAPA_TDNN_SC_SimAM, AAMSoftmaxLoss, SimAM
    print("   ✓ Phase 3 model imports successful")
    print(f"     - ECAPA_TDNN_SC_SimAM")
    print(f"     - SimAM")
    print(f"     - AAMSoftmaxLoss")
except Exception as e:
    print(f"   ✗ Model import failed: {e}")
    issues.append(f"Model import error: {e}")

# 7. Test Phase 2 checkpoint loading
print("\n7. Testing Phase 2 checkpoint loading...")
try:
    import torch
    from models import ECAPA_TDNN_SC_SimAM
    
    model = ECAPA_TDNN_SC_SimAM(
        input_size=config.N_MELS,
        lin_neurons=config.EMBEDDING_DIM,
        channels=config.CHANNELS,
        attention_channels=config.ATTENTION_CHANNELS,
        se_channels=config.SE_CHANNELS,
        sc_reduction=config.SC_REDUCTION,
        simam_eps=config.SIMAM_EPS
    )
    
    checkpoint = model.load_phase2_checkpoint(phase2_ckpt)
    
    print("   ✓ Phase 2 checkpoint loaded successfully")
    print(f"     Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"     Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    print(f"     Val Acc: {checkpoint.get('val_acc', 'N/A'):.2f}%")
    
except Exception as e:
    print(f"   ✗ Checkpoint loading failed: {e}")
    issues.append(f"Checkpoint loading error: {e}")

# 8. Check GPU
print("\n8. Checking GPU...")
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"   ✓ GPU available: {gpu_name}")
    print(f"     Memory: {gpu_memory:.1f} GB")
else:
    print("   ⚠️  No GPU available (training will be VERY slow on CPU)")
    issues.append("No GPU detected")

# 9. Check output directories
print("\n9. Checking output directories...")
for dir_name, dir_path in [
    ("Checkpoints", config.PHASE3_CHECKPOINT_DIR),
    ("Logs", config.PHASE3_LOGS_DIR)
]:
    if dir_path.exists():
        print(f"   ✓ {dir_name}: {dir_path}")
    else:
        print(f"   ⚠️  {dir_name} will be created: {dir_path}")

# Summary
print("\n" + "="*60)
print("VERIFICATION SUMMARY")
print("="*60)

if not issues:
    print("\n✅ ALL CHECKS PASSED!")
    print("\nYou're ready to train Phase 3:")
    print("  %run train_phase3_simam.py")
else:
    print(f"\n⚠️  {len(issues)} ISSUE(S) FOUND:")
    for i, issue in enumerate(issues, 1):
        print(f"  {i}. {issue}")
    print("\nPlease fix these issues before training.")

print("\n" + "="*60)
