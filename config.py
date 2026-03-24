"""
Deepfake Detection - Central Configuration
===========================================
All constants, paths, and hyperparameters for the deepfake detection pipeline.
GPU-optimized defaults for NVIDIA CUDA / AMD ROCm.
"""

import os
import tensorflow as tf

# ─── GPU Configuration ───────────────────────────────────────────────────────
# Auto-detect and configure GPU (works for both NVIDIA and AMD)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            # Allow GPU memory to grow dynamically (prevents OOM)
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU detected: {len(gpus)} device(s) — {[g.name for g in gpus]}")
    except RuntimeError as e:
        print(f"⚠️ GPU config error: {e}")
else:
    print("⚠️ No GPU detected — training will use CPU (much slower)")

# Enable mixed precision for NVIDIA GPUs (uses Tensor Cores on RTX/A100)
ENABLE_MIXED_PRECISION = True
if ENABLE_MIXED_PRECISION and gpus:
    try:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        print("✅ Mixed precision (float16) enabled — faster training on NVIDIA Tensor Cores")
    except Exception as e:
        print(f"⚠️ Mixed precision not available: {e}")

# XLA JIT compilation — DISABLED on Windows with Conda CUDA
# Conda's cudatoolkit doesn't include ptxas.exe / libdevice.10.bc that XLA needs.
# Enable only if you have the full NVIDIA CUDA Toolkit installed from nvidia.com.
# tf.config.optimizer.set_jit(True)

# ─── Project Paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
SAMPLE_DATA_DIR = os.path.join(BASE_DIR, "sample_data")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
LOG_DIR = os.path.join(BASE_DIR, "logs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Ensure directories exist
for _dir in [SAVED_MODELS_DIR, SAMPLE_DATA_DIR, DATASET_DIR, LOG_DIR, RESULTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ─── Model Paths ─────────────────────────────────────────────────────────────
IMAGE_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "image_detector.h5")
AUDIO_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "audio_detector.h5")
VIDEO_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "video_detector.h5")

# ─── Image Detection Config ──────────────────────────────────────────────────
IMAGE_SIZE = (299, 299)          # InceptionResNetV2 input size
IMAGE_CHANNELS = 3
IMAGE_INPUT_SHAPE = (*IMAGE_SIZE, IMAGE_CHANNELS)

# ─── Audio Detection Config ──────────────────────────────────────────────────
AUDIO_SAMPLE_RATE = 22050        # Standard sampling rate for librosa
AUDIO_DURATION = 5               # seconds - clips padded/truncated to this
N_MFCC = 40                     # Number of MFCC coefficients
AUDIO_MAX_LEN = int(AUDIO_SAMPLE_RATE * AUDIO_DURATION / 512) + 1  # ~216 frames

# ─── Video Detection Config ──────────────────────────────────────────────────
VIDEO_NUM_FRAMES = 20            # Number of frames to extract per video
VIDEO_INPUT_SHAPE = (VIDEO_NUM_FRAMES, *IMAGE_SIZE, IMAGE_CHANNELS)

# ─── Face Detection ──────────────────────────────────────────────────────────
FACE_CASCADE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "utils", "haarcascade_frontalface_default.xml"
)

# ─── Training Hyperparameters (GPU-Optimized) ────────────────────────────────
BATCH_SIZE = 32                  # Larger batches = better GPU utilization
EPOCHS = 100                     # More epochs with early stopping
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.15          # 15% for validation
TEST_SPLIT = 0.15                # 15% held-out for testing (never seen during training)
EARLY_STOPPING_PATIENCE = 10    # More patience for convergence
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.2          # More aggressive LR reduction
LABEL_SMOOTHING = 0.1            # Prevents overconfident predictions
WEIGHT_DECAY = 1e-5              # L2 regularization

# Fine-tuning config (Phase 2 — unfreeze base model partially)
FINE_TUNE_EPOCHS = 50
FINE_TUNE_LR = 1e-5              # 10x lower LR for fine-tuning
FINE_TUNE_LAYERS = 100           # Unfreeze last N layers of base model

# ─── Robust Overfitting Prevention ────────────────────────────────────────────
GRADIENT_CLIP_NORM = 1.0         # Clip gradients to prevent exploding gradients
COSINE_DECAY_ALPHA = 0.01        # Minimum LR ratio for cosine annealing schedule
SWA_START_FRACTION = 0.75        # Start Stochastic Weight Averaging at 75% of training
MAX_NORM_CONSTRAINT = 3.0        # MaxNorm kernel constraint on dense layers
NOISE_STDDEV = 0.01              # GaussianNoise stddev injected during training

# ─── Class Labels ────────────────────────────────────────────────────────────
CLASS_LABELS = {0: "REAL", 1: "FAKE"}
CONFIDENCE_THRESHOLD = 0.5

# ─── Dataset Structure ───────────────────────────────────────────────────────
IMAGE_DATASET_DIR = os.path.join(DATASET_DIR, "images")
AUDIO_DATASET_DIR = os.path.join(DATASET_DIR, "audio")
VIDEO_DATASET_DIR = os.path.join(DATASET_DIR, "videos")

# ─── Streamlit App Config ────────────────────────────────────────────────────
APP_TITLE = "🛡️ DeepFake Detection System"
APP_ICON = "🛡️"
APP_LAYOUT = "wide"

# Demo credentials (for prototype login)
DEMO_USERS = {
    "admin": "admin123",
    "user": "user123",
}
